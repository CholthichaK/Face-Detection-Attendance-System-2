import cv2
import os
import sys
import numpy as np
from deepface import DeepFace
import pickle
from datetime import datetime
import csv
import shutil
import time
import threading
import customtkinter as ctk
from PIL import Image, ImageTk
import tkinter.simpledialog as sd
import tkinter.messagebox as mb
from tkinter import ttk

# ================= CONFIG (PYINSTALLER SAFE) =================
if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DIR = os.path.join(BASE_DIR, "faces")
DB_FILE = os.path.join(BASE_DIR, "embeddings.pkl")
ATT_FILE = os.path.join(BASE_DIR, "attendance.csv")

CONF_THRESH = 30
VERIFY_COUNT = 5
VERIFY_WINDOW = 8
EXIT_TIMEOUT = 20
REGISTER_IMAGES = 30
REGISTER_INTERVAL = 0.5

os.makedirs(FACE_DIR, exist_ok=True)

# ================= STATE =================
DATABASE = {}
VERIFY_BUFFER = {}
SESSION = {}
CAMERA_RUNNING = False
CURRENT_FACES = 0

# ================= UTILS =================
def distance_to_conf(d, max_d=10):
    return round(max(0, 1 - d / max_d) * 100, 1)

def init_csv():
    if not os.path.exists(ATT_FILE):
        with open(ATT_FILE, "w", newline="") as f:
            csv.writer(f).writerow(
                ["Name", "Date", "Entry", "Exit", "Duration"]
            )

# ================= CAMERA HELPER (EXE FIX ONLY) =================
def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    time.sleep(1)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
        time.sleep(1)
    return cap

# ================= DATABASE =================
def build_database():
    db = {}
    for person in os.listdir(FACE_DIR):
        embeddings = []
        person_path = os.path.join(FACE_DIR, person)
        for img in os.listdir(person_path):
            try:
                e = DeepFace.represent(
                    os.path.join(person_path, img),
                    model_name="Facenet",
                    detector_backend="opencv",
                    enforce_detection=False
                )[0]["embedding"]
                embeddings.append(e)
            except:
                pass
        if embeddings:
            db[person] = embeddings
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

def load_database():
    global DATABASE
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            DATABASE = pickle.load(f)

# ================= ATTENDANCE =================
def mark_entry(name):
    SESSION[name] = {
        "entry": datetime.now(),
        "last_seen": datetime.now(),
        "inside": True
    }
    update_table()

def mark_exit(name):
    s = SESSION[name]
    now = datetime.now()
    dur = now - s["entry"]

    with open(ATT_FILE, "a", newline="") as f:
        csv.writer(f).writerow([
            name,
            now.strftime("%Y-%m-%d"),
            s["entry"].strftime("%H:%M:%S"),
            now.strftime("%H:%M:%S"),
            str(dur).split(".")[0]
        ])

    s["inside"] = False
    s["exit"] = now
    s["duration"] = str(dur).split(".")[0]
    update_table()

# ================= CAMERA =================
def draw_confidence_bar(frame, x, y, w, conf):
    bar_w = int((conf / 100) * w)

    if conf >= CONF_THRESH:
        color = (0, 200, 0)
    elif conf >= CONF_THRESH - 10:
        color = (0, 200, 200)
    else:
        color = (0, 0, 200)

    cv2.rectangle(frame, (x, y + w + 5),
                  (x + w, y + w + 15), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y + w + 5),
                  (x + bar_w, y + w + 15), color, -1)

def camera_loop():
    global CAMERA_RUNNING, CURRENT_FACES

    cap = open_camera(0)
    if not cap.isOpened():
        status_label.configure(text="Camera ERROR")
        return

    CAMERA_RUNNING = True

    while CAMERA_RUNNING:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = DeepFace.extract_faces(
            frame, detector_backend="opencv", enforce_detection=False
        )
        CURRENT_FACES = len(faces)
        now = datetime.now()

        for face in faces:
            a = face["facial_area"]
            x, y, w, h = a["x"], a["y"], a["w"], a["h"]
            crop = frame[y:y+h, x:x+w]

            try:
                emb = DeepFace.represent(
                    crop,
                    model_name="Facenet",
                    detector_backend="opencv",
                    enforce_detection=False
                )[0]["embedding"]
            except:
                continue

            best_name, best_conf = None, 0
            for name, embs in DATABASE.items():
                d = min(np.linalg.norm(np.array(e) - emb) for e in embs)
                conf = distance_to_conf(d)
                if conf > best_conf:
                    best_name, best_conf = name, conf

            if best_conf >= CONF_THRESH:
                VERIFY_BUFFER.setdefault(best_name, [])
                VERIFY_BUFFER[best_name].append(time.time())
                VERIFY_BUFFER[best_name] = [
                    t for t in VERIFY_BUFFER[best_name]
                    if time.time() - t <= VERIFY_WINDOW
                ]

                if len(VERIFY_BUFFER[best_name]) >= VERIFY_COUNT:
                    if best_name not in SESSION:
                        mark_entry(best_name)
                    SESSION[best_name]["last_seen"] = now

                label = f"{best_name} ({best_conf}%)"
                color = (0, 255, 0)
            else:
                label = f"Unknown ({best_conf}%)"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            draw_confidence_bar(frame, x, y, w, best_conf)

        for name, s in list(SESSION.items()):
            if s["inside"] and (now - s["last_seen"]).seconds > EXIT_TIMEOUT:
                mark_exit(name)

        img = ImageTk.PhotoImage(
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        )
        cam_label.configure(image=img)
        cam_label.image = img
        status_label.configure(text=f"Camera ON | Faces: {CURRENT_FACES}")

    cap.release()

# ================= REGISTRATION =================
def register():
    name = sd.askstring("Register", "Enter name")
    if not name:
        return

    save_dir = os.path.join(FACE_DIR, name)
    os.makedirs(save_dir, exist_ok=True)

    cap = open_camera(0)
    if not cap.isOpened():
        mb.showerror("Camera Error", "Cannot open camera")
        return

    captured = 0
    last_capture = 0

    while captured < REGISTER_IMAGES:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = DeepFace.extract_faces(
            frame, detector_backend="opencv", enforce_detection=False
        )

        if faces:
            a = faces[0]["facial_area"]
            x, y, w, h = a["x"], a["y"], a["w"], a["h"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            now = time.time()
            if now - last_capture >= REGISTER_INTERVAL:
                cv2.imwrite(os.path.join(save_dir, f"{captured}.jpg"),
                            frame[y:y+h, x:x+w])
                captured += 1
                last_capture = now

        cv2.putText(frame, f"Registering: {name}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Captured: {captured}/{REGISTER_IMAGES}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Face Registration", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured >= 5:
        build_database()
        load_database()
        mb.showinfo("Success", f"{name} registered successfully")
    else:
        shutil.rmtree(save_dir, ignore_errors=True)
        mb.showwarning("Failed", "Registration cancelled")

# ================= ADMIN =================
def delete_person():
    name = sd.askstring("Delete", "Enter name")
    if name and os.path.exists(os.path.join(FACE_DIR, name)):
        if mb.askyesno("Confirm", f"Delete {name}?"):
            shutil.rmtree(os.path.join(FACE_DIR, name))
            build_database()
            load_database()

def reset_system():
    if mb.askyesno("Confirm", "Reset system?"):
        shutil.rmtree(FACE_DIR, ignore_errors=True)
        os.makedirs(FACE_DIR)
        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)
        SESSION.clear()
        update_table()

# ================= UI =================
ctk.set_appearance_mode("dark")
app = ctk.CTk()
app.geometry("1150x700")
app.title("Face Attendance System")

ctk.CTkLabel(app, text="Face Attendance System",
             font=("Segoe UI", 24, "bold")).pack(pady=10)

main = ctk.CTkFrame(app)
main.pack(fill="both", expand=True, padx=10, pady=10)

left = ctk.CTkFrame(main, width=230)
left.pack(side="left", fill="y", padx=10)

right = ctk.CTkFrame(main)
right.pack(side="right", fill="both", expand=True)

cam_label = ctk.CTkLabel(right, text="")
cam_label.pack(pady=10)

table_frame = ctk.CTkFrame(right)
table_frame.pack(fill="x", padx=10, pady=10)

cols = ("Name", "Entry", "Exit", "Duration")
table = ttk.Treeview(table_frame, columns=cols, show="headings", height=6)
for c in cols:
    table.heading(c, text=c)
    table.column(c, anchor="center")
table.pack(fill="x")

def update_table():
    table.delete(*table.get_children())
    for name, s in SESSION.items():
        table.insert("", "end", values=(
            name,
            s["entry"].strftime("%H:%M:%S"),
            s.get("exit", "—"),
            s.get("duration", "—")
        ))

status_label = ctk.CTkLabel(app, text="Camera OFF")
status_label.pack(fill="x", padx=10, pady=5)

def start_camera():
    SESSION.clear()
    VERIFY_BUFFER.clear()
    threading.Thread(target=camera_loop, daemon=True).start()

def stop_camera():
    global CAMERA_RUNNING
    CAMERA_RUNNING = False
    status_label.configure(text="Camera OFF")

ctk.CTkButton(left, text="➕ Register", command=register).pack(pady=8)
ctk.CTkButton(left, text="🎥 Start Camera", command=start_camera).pack(pady=8)
ctk.CTkButton(left, text="⏹ Stop Camera", command=stop_camera).pack(pady=8)
ctk.CTkButton(left, text="🗑 Delete Person", command=delete_person).pack(pady=8)
ctk.CTkButton(left, text="🔥 Reset System", command=reset_system).pack(pady=8)
ctk.CTkButton(left, text="❌ Exit", command=app.destroy).pack(pady=20)

# ================= INIT =================
init_csv()
load_database()
app.mainloop()
