"""
HỆ THỐNG CẢNH BÁO NGỦ GẬT — AI Computer Vision (FIXED VERSION)
"""

from flask import Flask, Response, jsonify, render_template
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import math

app = Flask(__name__)

# ══════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════
EAR_THRESHOLD = 0.21
ALERT_SECONDS = 3.0
SMOOTH_FRAMES = 3

LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

# ══════════════════════════════════════════
# GLOBAL STATE
# ══════════════════════════════════════════
state = {
    "active": False,
    "alerting": False,
    "face_detected": False,
    "ear": 0.0,
    "closed_start": None,
    "closed_secs": 0.0,
    "alert_count": 0,
    "fps": 0,
}
lock = threading.Lock()

# ══════════════════════════════════════════
# INIT CAMERA (FIX QUAN TRỌNG)
# ══════════════════════════════════════════
print("[INFO] Khoi tao camera...")
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("[WARN] CAP_DSHOW loi, fallback...")
    camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("[INFO] Camera opened:", camera.isOpened())

# ══════════════════════════════════════════
# INIT MEDIAPIPE (chỉ 1 lần)
# ══════════════════════════════════════════
print("[INFO] Loading MediaPipe...")
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)
print("[INFO] Model ready!")

# ══════════════════════════════════════════
# UTILS
# ══════════════════════════════════════════
def euclidean(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def compute_ear(lm, idx, w, h):
    pts = [(int(lm[i].x*w), int(lm[i].y*h)) for i in idx]
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    hz = euclidean(pts[0], pts[3])
    return (v1+v2)/(2.0*hz) if hz > 0 else 0.0

# ══════════════════════════════════════════
# VIDEO STREAM
# ══════════════════════════════════════════
def generate_frames():
    ear_buffer = []
    fps_counter = 0
    fps_timer = time.time()

    while True:
        ret, frame = camera.read()

        if not ret:
            camera.grab()
            ret, frame = camera.retrieve()

        if not ret:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera error!", (120,240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # FPS
        fps_counter += 1
        if time.time() - fps_timer >= 1:
            with lock:
                state["fps"] = fps_counter
            fps_counter = 0
            fps_timer = time.time()

        with lock:
            is_active = state["active"]

        if not is_active:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0,0), (w,h), (30,30,30), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, "HE THONG DANG TAT",
                        (w//2-170, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120,120,120), 2)

            with lock:
                state.update({
                    "face_detected": False,
                    "ear": 0.0,
                    "closed_secs": 0.0,
                    "alerting": False,
                    "closed_start": None
                })

        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            face_found = results.multi_face_landmarks is not None

            with lock:
                state["face_detected"] = face_found

            if face_found:
                lm = results.multi_face_landmarks[0].landmark

                ear_l = compute_ear(lm, LEFT_EYE_IDX, w, h)
                ear_r = compute_ear(lm, RIGHT_EYE_IDX, w, h)

                ear_avg = (ear_l + ear_r) / 2.0

                ear_buffer.append(ear_avg)
                if len(ear_buffer) > SMOOTH_FRAMES:
                    ear_buffer.pop(0)

                ear_s = sum(ear_buffer) / len(ear_buffer)

                with lock:
                    state["ear"] = round(ear_s, 3)

                # Draw eye points
                for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                    px = int(lm[idx].x*w)
                    py = int(lm[idx].y*h)
                    cv2.circle(frame, (px, py), 2, (0,255,180), -1)

                now = time.time()

                with lock:
                    if ear_s < EAR_THRESHOLD:
                        if state["closed_start"] is None:
                            state["closed_start"] = now

                        dur = now - state["closed_start"]
                        state["closed_secs"] = round(dur, 1)

                        if dur >= ALERT_SECONDS and not state["alerting"]:
                            state["alerting"] = True
                            state["alert_count"] += 1
                    else:
                        state.update({
                            "closed_start": None,
                            "closed_secs": 0.0,
                            "alerting": False
                        })

                    alerting = state["alerting"]
                    closed_s = state["closed_secs"]
                    ear_val = state["ear"]

                if alerting:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0,0), (w,h), (0,0,200), -1)
                    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
                    cv2.putText(frame, "! CANH BAO NGU GAT !",
                                (30, h-20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,255), 2)

            else:
                ear_buffer.clear()
                with lock:
                    state.update({
                        "closed_start": None,
                        "closed_secs": 0.0,
                        "alerting": False
                    })
                cv2.putText(frame, "Khong thay khuon mat",
                            (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,120,255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() + b'\r\n')

# ══════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    with lock:
        return jsonify(dict(state))

@app.route('/api/toggle', methods=['POST'])
def toggle():
    with lock:
        state["active"] = not state["active"]
        if not state["active"]:
            state.update({
                "alerting": False,
                "closed_start": None,
                "closed_secs": 0.0
            })
        return jsonify({"active": state["active"]})

# ══════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════
if __name__ == '__main__':
    try:
        app.run(host='0.0.0.0',
                port=5000,
                debug=False,
                threaded=True,
                use_reloader=False)
    finally:
        camera.release()
        print("[INFO] Camera released")