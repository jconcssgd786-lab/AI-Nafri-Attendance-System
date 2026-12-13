"""
AI Nafri Attendance Management System
Streamlit + OpenCV LBPH + SQLite

Run:
    pip install -r requirements.txt
    streamlit run app.py

Important:
- Uses OpenCV's LBPH face recognizer (opencv-contrib-python).
- Haar-cascade detection + LBPH matching is a practical offline baseline,
  not proof of identity. Do not use it as the sole basis for disciplinary,
  payroll, or other high-impact decisions.
- A camera photo can be spoofed. This version does NOT implement reliable
  liveness detection. Supervise attendance and retain a manual correction path.
"""

from __future__ import annotations

import os
import io
import csv
import sqlite3
import hashlib
from datetime import datetime, date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "nafri_data"
FACES_DIR = DATA_DIR / "faces"
MODEL_DIR = DATA_DIR / "model"
DB_PATH = DATA_DIR / "nafri_attendance.db"
MODEL_PATH = MODEL_DIR / "lbph_model.yml"
LABELS_PATH = MODEL_DIR / "labels.csv"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

DATA_DIR.mkdir(exist_ok=True)
FACES_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="AI Nafri Attendance", page_icon="🛡️", layout="wide")

# ------------------------------- Database ---------------------------------

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS personnel (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pcnf_no TEXT UNIQUE NOT NULL,
                rank TEXT NOT NULL,
                full_name TEXT NOT NULL,
                designation TEXT DEFAULT '',
                cnic TEXT DEFAULT '',
                mobile TEXT DEFAULT '',
                posting TEXT DEFAULT '',
                active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                personnel_id INTEGER NOT NULL,
                attendance_date TEXT NOT NULL,
                status TEXT NOT NULL,
                in_time TEXT,
                out_time TEXT,
                method TEXT NOT NULL,
                confidence REAL,
                remarks TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE(personnel_id, attendance_date),
                FOREIGN KEY(personnel_id) REFERENCES personnel(id)
            )
        """)
        conn.commit()

init_db()

# ------------------------------ Face engine -------------------------------

def face_detector():
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        raise RuntimeError("OpenCV Haar cascade could not be loaded.")
    return detector

def image_to_gray(image_bytes):
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(pil)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

def detect_faces(gray):
    detector = face_detector()
    gray_eq = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray_eq, scaleFactor=1.1, minNeighbors=5,
        minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE
    )
    return gray_eq, faces

def normalize_face(gray, rect):
    x, y, w, h = [int(v) for v in rect]
    crop = gray[y:y+h, x:x+w]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)

def lbph_available():
    return hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")

def safe_folder_name(pcnf):
    return hashlib.sha256(pcnf.encode("utf-8")).hexdigest()[:16]

def person_face_dir(pcnf):
    folder = FACES_DIR / safe_folder_name(pcnf)
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def save_face_samples(pcnf, uploaded_files):
    saved = 0
    for idx, uploaded in enumerate(uploaded_files):
        try:
            gray = image_to_gray(uploaded.getvalue())
            gray, faces = detect_faces(gray)
            if len(faces) == 0:
                continue
            # Use largest detected face to reduce accidental background faces.
            rect = max(faces, key=lambda r: int(r[2]) * int(r[3]))
            face = normalize_face(gray, rect)
            if face is not None:
                filename = person_face_dir(pcnf) / f"sample_{datetime.now().strftime('%Y%m%d%H%M%S%f')}_{idx}.png"
                cv2.imwrite(str(filename), face)
                saved += 1
        except Exception:
            continue
    return saved

def train_model():
    if not lbph_available():
        raise RuntimeError(
            "LBPH is unavailable. Install opencv-contrib-python (not opencv-python), "
            "then restart the app."
        )
    images, labels = [], []
    label_to_pcnf = {}
    with get_conn() as conn:
        people = conn.execute("SELECT pcnf_no FROM personnel WHERE active=1 ORDER BY pcnf_no").fetchall()
    for label, row in enumerate(people):
        pcnf = row["pcnf_no"]
        folder = person_face_dir(pcnf)
        person_count = 0
        for path in folder.glob("*.png"):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.shape == (200, 200):
                images.append(img)
                labels.append(label)
                person_count += 1
        if person_count:
            label_to_pcnf[label] = pcnf
    if not images:
        raise RuntimeError("No valid face samples found. Register personnel face photos first.")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=75.0
    )
    recognizer.train(images, np.array(labels, dtype=np.int32))
    recognizer.write(str(MODEL_PATH))
    pd.DataFrame(
        [{"label": k, "pcnf_no": v} for k, v in label_to_pcnf.items()]
    ).to_csv(LABELS_PATH, index=False)
    return len(images), len(label_to_pcnf)

def load_model():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists() or not lbph_available():
        return None, {}
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    try:
        recognizer.read(str(MODEL_PATH))
        df = pd.read_csv(LABELS_PATH)
        mapping = {int(r.label): str(r.pcnf_no) for r in df.itertuples()}
        return recognizer, mapping
    except Exception:
        return None, {}

def recognize_image(image_bytes):
    recognizer, mapping = load_model()
    if recognizer is None:
        raise RuntimeError("Face model is not trained. Register faces and train the model first.")
    gray = image_to_gray(image_bytes)
    gray, faces = detect_faces(gray)
    if len(faces) == 0:
        return [], gray
    matches = []
    for rect in faces:
        face = normalize_face(gray, rect)
        if face is None:
            continue
        label, confidence = recognizer.predict(face)
        pcnf = mapping.get(int(label))
        # LBPH confidence is a distance; lower is better.
        if pcnf and float(confidence) <= 75.0:
            matches.append({"pcnf_no": pcnf, "confidence": float(confidence), "rect": rect})
    return matches, gray

# ------------------------------- Helpers ----------------------------------

def get_person_by_pcnf(pcnf):
    with get_conn() as conn:
        return conn.execute("SELECT * FROM personnel WHERE pcnf_no=?", (pcnf,)).fetchone()

def mark_attendance(pcnf, method="AI Face Recognition", confidence=None, status="Present", remarks=""):
    person = get_person_by_pcnf(pcnf)
    if not person:
        return False, "Personnel record not found."
    now = datetime.now()
    today = date.today().isoformat()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM attendance WHERE personnel_id=? AND attendance_date=?",
            (person["id"], today)
        ).fetchone()
        if existing:
            return False, f"Attendance already marked today for {pcnf}."
        conn.execute("""
            INSERT INTO attendance
            (personnel_id, attendance_date, status, in_time, method, confidence, remarks, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            person["id"], today, status, now.strftime("%H:%M:%S"),
            method, confidence, remarks, now.isoformat(timespec="seconds")
        ))
        conn.commit()
    return True, f"Attendance marked for {person['rank']} {person['full_name']} ({pcnf})."

def attendance_dataframe(start_date=None, end_date=None):
    query = """
        SELECT a.attendance_date AS Date, p.pcnf_no AS PCNF,
               p.rank AS Rank, p.full_name AS Name, p.designation AS Designation,
               p.posting AS Posting, a.status AS Status, a.in_time AS In_Time,
               a.out_time AS Out_Time, a.method AS Method,
               a.confidence AS Match_Distance, a.remarks AS Remarks
        FROM attendance a JOIN personnel p ON p.id=a.personnel_id
    """
    params = []
    clauses = []
    if start_date:
        clauses.append("a.attendance_date >= ?")
        params.append(str(start_date))
    if end_date:
        clauses.append("a.attendance_date <= ?")
        params.append(str(end_date))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY a.attendance_date DESC, p.pcnf_no"
    with get_conn() as conn:
        return pd.read_sql_query(query, conn, params=params)

def personnel_dataframe():
    with get_conn() as conn:
        return pd.read_sql_query("""
            SELECT pcnf_no AS PCNF, rank AS Rank, full_name AS Name,
                   designation AS Designation, cnic AS CNIC, mobile AS Mobile,
                   posting AS Posting, CASE active WHEN 1 THEN 'Active' ELSE 'Inactive' END AS Status
            FROM personnel ORDER BY pcnf_no
        """, conn)

def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")

# ------------------------------- Login ------------------------------------

def check_login():
    # Set NAFRI_ADMIN_PASSWORD in the environment before deployment.
    configured = os.getenv("NAFRI_ADMIN_PASSWORD", "change-this-password")
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if st.session_state.authenticated:
        return True
    st.title("🛡️ AI Nafri Attendance")
    st.caption("Secure personnel attendance management")
    if configured == "change-this-password":
        st.warning("Default password is active. Set NAFRI_ADMIN_PASSWORD before using real personnel data.")
    with st.form("login_form"):
        password = st.text_input("Administrator password", type="password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        if hashlib.sha256(password.encode()).hexdigest() == hashlib.sha256(configured.encode()).hexdigest():
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False

if not check_login():
    st.stop()

# -------------------------------- Sidebar ----------------------------------

st.sidebar.title("🛡️ AI Nafri Attendance")
st.sidebar.caption("NCS / Punjab CNF")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Personnel", "Excel Nominal Roll Import", "Face Registration", "AI Attendance", "Attendance Register", "Reports", "Settings"]
)
st.sidebar.divider()
if st.sidebar.button("Sign out", use_container_width=True):
    st.session_state.authenticated = False
    st.rerun()

# -------------------------------- Dashboard --------------------------------

if page == "Dashboard":
    st.title("AI Nafri Attendance Dashboard")
    today = date.today().isoformat()
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM personnel WHERE active=1").fetchone()[0]
        present = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE attendance_date=? AND status='Present'", (today,)
        ).fetchone()[0]
        leave = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE attendance_date=? AND status='Leave'", (today,)
        ).fetchone()[0]
        marked = conn.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date=?", (today,)).fetchone()[0]
    absent = max(total - marked, 0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Strength", total)
    c2.metric("Present Today", present)
    c3.metric("Leave Today", leave)
    c4.metric("Not Marked", absent)
    st.subheader("Today's Attendance")
    today_df = attendance_dataframe(today, today)
    if today_df.empty:
        st.info("No attendance has been recorded today.")
    else:
        st.dataframe(today_df, use_container_width=True, hide_index=True)
    st.caption("“Not Marked” means no attendance entry exists; it does not independently confirm absence.")

# -------------------------------- Personnel --------------------------------

elif page == "Personnel":
    st.title("Personnel Management")
    with st.expander("➕ Add New Personnel", expanded=False):
        with st.form("add_person"):
            a, b = st.columns(2)
            pcnf = a.text_input("PCNF Number *").strip()
            rank = b.text_input("Rank *").strip()
            name = a.text_input("Full Name *").strip()
            designation = b.text_input("Designation")
            cnic = a.text_input("CNIC")
            mobile = b.text_input("Mobile")
            posting = a.text_input("Posting / Station")
            add = st.form_submit_button("Save Personnel")
        if add:
            if not pcnf or not rank or not name:
                st.error("PCNF Number, Rank and Full Name are required.")
            else:
                try:
                    with get_conn() as conn:
                        conn.execute("""
                            INSERT INTO personnel
                            (pcnf_no, rank, full_name, designation, cnic, mobile, posting, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """, (pcnf, rank, name, designation, cnic, mobile, posting,
                              datetime.now().isoformat(timespec="seconds")))
                        conn.commit()
                    st.success("Personnel record saved.")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("This PCNF Number already exists.")
    df = personnel_dataframe()
    st.subheader("Personnel Nominal Roll")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download Personnel CSV", csv_bytes(df), "nafri_personnel.csv", "text/csv")
    st.subheader("Edit / Deactivate Personnel")
    with get_conn() as conn:
        people = conn.execute("SELECT * FROM personnel ORDER BY pcnf_no").fetchall()
    if people:
        choices = {f"{p['pcnf_no']} - {p['rank']} {p['full_name']}": p["pcnf_no"] for p in people}
        selected_label = st.selectbox("Select personnel", list(choices))
        selected = get_person_by_pcnf(choices[selected_label])
        with st.form("edit_person"):
            x, y = st.columns(2)
            erank = x.text_input("Rank", selected["rank"])
            ename = y.text_input("Full Name", selected["full_name"])
            edesig = x.text_input("Designation", selected["designation"] or "")
            ecnic = y.text_input("CNIC", selected["cnic"] or "")
            emobile = x.text_input("Mobile", selected["mobile"] or "")
            eposting = y.text_input("Posting", selected["posting"] or "")
            active = st.checkbox("Active", value=bool(selected["active"]))
            save = st.form_submit_button("Update Record")
        if save:
            with get_conn() as conn:
                conn.execute("""
                    UPDATE personnel SET rank=?, full_name=?, designation=?, cnic=?,
                    mobile=?, posting=?, active=? WHERE pcnf_no=?
                """, (erank, ename, edesig, ecnic, emobile, eposting, int(active), selected["pcnf_no"]))
                conn.commit()
            st.success("Personnel record updated.")
            st.rerun()

# ------------------------- Excel Nominal Roll Import -----------------------

elif page == "Excel Nominal Roll Import":
    st.title("Excel Nominal Roll Import")
    st.write("Upload an Excel nominal roll. New PCNF numbers will be added; existing PCNF numbers will be updated.")
    st.info("Required columns: PCNF No, Rank, Name. Optional columns: Designation, CNIC, Mobile, Posting.")
    template = pd.DataFrame([
        {"PCNF No": "PCNF-0001", "Rank": "Insp", "Name": "Ali Ahmad",
         "Designation": "Inspector", "CNIC": "", "Mobile": "", "Posting": "NCS Sargodha"},
        {"PCNF No": "PCNF-0002", "Rank": "ASI", "Name": "Ahmed Khan",
         "Designation": "ASI", "CNIC": "", "Mobile": "", "Posting": "NCS Sargodha"},
    ])
    template_buffer = io.BytesIO()
    with pd.ExcelWriter(template_buffer, engine="openpyxl") as writer:
        template.to_excel(writer, index=False, sheet_name="Nominal Roll")
    st.download_button("Download Excel Template", template_buffer.getvalue(),
                       "nafri_nominal_roll_template.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    upload = st.file_uploader("Choose nominal roll Excel file", type=["xlsx", "xls"])
    if upload is not None:
        try:
            incoming = pd.read_excel(upload, dtype=str).fillna("")
            st.subheader("Preview")
            st.dataframe(incoming.head(20), use_container_width=True, hide_index=True)
            aliases = {
                "pcnf": "pcnf_no", "pcnf no": "pcnf_no", "pcnf number": "pcnf_no",
                "pcnf #": "pcnf_no", "service no": "pcnf_no", "service number": "pcnf_no",
                "rank": "rank", "name": "full_name", "full name": "full_name",
                "personnel name": "full_name", "designation": "designation",
                "cnic": "cnic", "mobile": "mobile", "mobile no": "mobile",
                "posting": "posting", "station": "posting"
            }
            normalized = {}
            for col in incoming.columns:
                key = " ".join(str(col).strip().lower().replace("_", " ").split())
                if key in aliases:
                    normalized[col] = aliases[key]
            data = incoming.rename(columns=normalized)
            missing_cols = [c for c in ["pcnf_no", "rank", "full_name"] if c not in data.columns]
            if missing_cols:
                st.error("Missing required column(s): " + ", ".join(missing_cols) +
                         ". Please use the provided template or supported column headings.")
            else:
                for optional in ["designation", "cnic", "mobile", "posting"]:
                    if optional not in data.columns:
                        data[optional] = ""
                data = data[["pcnf_no", "rank", "full_name", "designation", "cnic", "mobile", "posting"]].copy()
                for col in data.columns:
                    data[col] = data[col].astype(str).str.strip()

                if st.button("Import / Update Personnel", type="primary"):
                    results = []
                    seen = set()
                    with get_conn() as conn:
                        for idx, row in data.iterrows():
                            excel_row = int(idx) + 2
                            pcnf, rank_value, name_value = row["pcnf_no"], row["rank"], row["full_name"]
                            if not pcnf or not rank_value or not name_value:
                                results.append({"Excel Row": excel_row, "PCNF": pcnf, "Result": "Skipped",
                                                "Details": "PCNF No, Rank and Name are required."})
                                continue
                            normalized_pcnf = pcnf.upper()
                            if normalized_pcnf in seen:
                                results.append({"Excel Row": excel_row, "PCNF": pcnf, "Result": "Skipped",
                                                "Details": "Duplicate PCNF number within uploaded file."})
                                continue
                            seen.add(normalized_pcnf)
                            existing = conn.execute(
                                "SELECT id FROM personnel WHERE UPPER(pcnf_no)=?", (normalized_pcnf,)
                            ).fetchone()
                            if existing:
                                conn.execute("""
                                    UPDATE personnel
                                    SET rank=?, full_name=?, designation=?, cnic=?, mobile=?, posting=?, active=1
                                    WHERE id=?
                                """, (rank_value, name_value, row["designation"], row["cnic"],
                                      row["mobile"], row["posting"], existing["id"]))
                                result, detail = "Updated", "Existing personnel record updated."
                            else:
                                conn.execute("""
                                    INSERT INTO personnel
                                    (pcnf_no, rank, full_name, designation, cnic, mobile, posting, created_at)
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """, (pcnf, rank_value, name_value, row["designation"], row["cnic"],
                                      row["mobile"], row["posting"], datetime.now().isoformat(timespec="seconds")))
                                result, detail = "Added", "New personnel record added."
                            results.append({"Excel Row": excel_row, "PCNF": pcnf,
                                            "Result": result, "Details": detail})
                        conn.commit()
                    result_df = pd.DataFrame(results)
                    st.session_state["nafri_import_results"] = result_df
                    added = int((result_df["Result"] == "Added").sum()) if not result_df.empty else 0
                    updated = int((result_df["Result"] == "Updated").sum()) if not result_df.empty else 0
                    skipped = int((result_df["Result"] == "Skipped").sum()) if not result_df.empty else 0
                    st.success(f"Import completed: {added} added, {updated} updated, {skipped} skipped.")

                if "nafri_import_results" in st.session_state:
                    st.subheader("Latest Import Results")
                    result_df = st.session_state["nafri_import_results"]
                    st.dataframe(result_df, use_container_width=True, hide_index=True)
                    st.download_button("Download Import Summary", csv_bytes(result_df),
                                       "nafri_import_summary.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not read this Excel file: {exc}")

# ---------------------------- Face Registration ---------------------------

elif page == "Face Registration":
    st.title("Face Registration")
    st.warning("Use clear, front-facing photos with one person's face. Obtain staff consent and restrict access to face data.")
    with get_conn() as conn:
        people = conn.execute("SELECT pcnf_no, rank, full_name FROM personnel WHERE active=1 ORDER BY pcnf_no").fetchall()
    if not people:
        st.info("Add personnel records before registering faces.")
    else:
        choices = {f"{p['pcnf_no']} - {p['rank']} {p['full_name']}": p["pcnf_no"] for p in people}
        selected = choices[st.selectbox("Select personnel", list(choices))]
        st.write("Upload 3–5 clear photos from slightly different angles, or capture a photo below.")
        uploads = st.file_uploader("Upload face photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        camera_photo = st.camera_input("Capture face photo")
        files_to_save = list(uploads or [])
        if camera_photo is not None:
            files_to_save.append(camera_photo)
        if st.button("Save Face Samples", type="primary", disabled=(len(files_to_save) == 0)):
            count = save_face_samples(selected, files_to_save)
            if count:
                st.success(f"Saved {count} face sample(s) for {selected}.")
            else:
                st.error("No face detected. Use a brighter, front-facing photo with one visible face.")
        st.divider()
        if st.button("Train / Update AI Face Model", type="primary"):
            try:
                count, persons = train_model()
                st.success(f"Model trained using {count} face samples from {persons} personnel.")
            except Exception as exc:
                st.error(str(exc))

# ------------------------------ AI Attendance -----------------------------

elif page == "AI Attendance":
    st.title("AI Face Recognition Attendance")
    st.info("Capture one person at a time in good lighting. Recognition is an aid, not a verified identity check.")
    photo = st.camera_input("Capture attendance photo")
    if photo is not None:
        try:
            matches, gray = recognize_image(photo.getvalue())
            if not matches:
                st.warning("No known face confidently matched. Try again or use the supervised manual register.")
            else:
                # Prevent duplicate marks for the same person in one camera frame.
                unique = {}
                for match in matches:
                    old = unique.get(match["pcnf_no"])
                    if old is None or match["confidence"] < old["confidence"]:
                        unique[match["pcnf_no"]] = match
                for pcnf, match in unique.items():
                    person = get_person_by_pcnf(pcnf)
                    if not person or not person["active"]:
                        st.warning(f"{pcnf}: inactive or missing personnel record.")
                        continue
                    st.write(f"**Matched:** {person['rank']} {person['full_name']} — {pcnf}")
                    st.caption(f"LBPH distance: {match['confidence']:.1f} (lower is a closer match)")
                    if st.button(f"Confirm attendance for {pcnf}", key=f"confirm_{pcnf}"):
                        ok, message = mark_attendance(pcnf, confidence=match["confidence"])
                        (st.success if ok else st.warning)(message)
        except Exception as exc:
            st.error(str(exc))
    st.divider()
    st.subheader("Supervised Manual Attendance")
    with get_conn() as conn:
        people = conn.execute("SELECT pcnf_no, rank, full_name FROM personnel WHERE active=1 ORDER BY pcnf_no").fetchall()
    if people:
        opts = {f"{p['pcnf_no']} - {p['rank']} {p['full_name']}": p["pcnf_no"] for p in people}
        with st.form("manual_attendance"):
            selected_pcnf = opts[st.selectbox("Personnel", list(opts))]
            status = st.selectbox("Status", ["Present", "Leave", "Official Duty", "Absent"])
            remarks = st.text_input("Remarks")
            submit = st.form_submit_button("Save Manual Attendance")
        if submit:
            ok, msg = mark_attendance(selected_pcnf, method="Manual (Supervised)", status=status, remarks=remarks)
            (st.success if ok else st.warning)(msg)

# ---------------------------- Attendance Register -------------------------

elif page == "Attendance Register":
    st.title("Attendance Register")
    d1, d2 = st.columns(2)
    start = d1.date_input("From date", value=date.today().replace(day=1))
    end = d2.date_input("To date", value=date.today())
    if start > end:
        st.error("From date cannot be after To date.")
    else:
        df = attendance_dataframe(start, end)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download Register CSV", csv_bytes(df), "nafri_attendance_register.csv", "text/csv")
    st.caption("One attendance entry per person per day is enforced. Corrections should be made by an authorized administrator in the database or a future correction module.")

# -------------------------------- Reports ----------------------------------

elif page == "Reports":
    st.title("Attendance Reports")
    d1, d2 = st.columns(2)
    start = d1.date_input("Report from", value=date.today().replace(day=1), key="r_start")
    end = d2.date_input("Report to", value=date.today(), key="r_end")
    if start <= end:
        df = attendance_dataframe(start, end)
        if not df.empty:
            summary = df.groupby(["Status"]).size().reset_index(name="Count")
            c1, c2 = st.columns(2)
            c1.subheader("Status Summary")
            c1.dataframe(summary, hide_index=True, use_container_width=True)
            c2.subheader("Daily Attendance")
            daily = df.groupby(["Date", "Status"]).size().unstack(fill_value=0)
            c2.dataframe(daily, use_container_width=True)
        else:
            st.info("No attendance data for the selected period.")
        st.download_button("Export Report CSV", csv_bytes(df), "nafri_attendance_report.csv", "text/csv")
        try:
            excel = io.BytesIO()
            with pd.ExcelWriter(excel, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Attendance")
                (df.groupby(["Status"]).size().reset_index(name="Count")
                 .to_excel(writer, index=False, sheet_name="Summary"))
            st.download_button("Export Report Excel", excel.getvalue(),
                               "nafri_attendance_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as exc:
            st.warning(f"Excel export unavailable: {exc}")
    else:
        st.error("From date cannot be after To date.")

# -------------------------------- Settings ---------------------------------

elif page == "Settings":
    st.title("Settings & Data Information")
    st.markdown("""
    **Data storage**
    - SQLite database: `nafri_data/nafri_attendance.db`
    - Face samples: `nafri_data/faces/`
    - Trained model: `nafri_data/model/`

    **Security checklist**
    1. Set a strong `NAFRI_ADMIN_PASSWORD` environment variable.
    2. Keep the computer and data folder access-controlled.
    3. Back up the complete `nafri_data` folder regularly.
    4. Obtain appropriate consent and follow applicable departmental policies.
    5. Keep a supervised manual verification process. Face recognition can make mistakes.
    6. This app does not provide reliable anti-spoofing/liveness detection.
    """)
    st.subheader("System status")
    st.write("OpenCV version:", cv2.__version__)
    st.write("LBPH available:", lbph_available())
    st.write("Model trained:", MODEL_PATH.exists())
    st.write("Database:", str(DB_PATH))
    st.subheader("Backup")
    if st.button("Prepare database backup"):
        backup_path = DATA_DIR / f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
        with get_conn() as source, sqlite3.connect(backup_path) as target:
            source.backup(target)
        st.success(f"Database backup created: {backup_path.name}")
