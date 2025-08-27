# cliente.py
import os
import time
import threading
import cv2
from flask import Flask, Response, jsonify

# ==========================
# Configuración
# ==========================
STREAM_URL   = os.getenv("STREAM_URL", "http://127.0.0.1:5000/video")
CASCADE_PATH = os.getenv("CASCADE_PATH", "/app/haarcascade_frontalface_default.xml")

# Parámetros del detector (ajusta si detecta de más o de menos)
SCALE_FACTOR = float(os.getenv("SCALE_FACTOR", "1.2"))   # 1.1–1.3 típico
MIN_NEIGHBORS = int(os.getenv("MIN_NEIGHBORS", "5"))     # 3–6 típico
MIN_SIZE = int(os.getenv("MIN_SIZE", "40"))              # tamaño mínimo de cara en px

# ==========================
# Inicialización
# ==========================
cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    raise SystemExit(f"[ERROR] No se pudo abrir el stream: {STREAM_URL}")

if not os.path.exists(CASCADE_PATH):
    raise SystemExit(f"[ERROR] No se encontró el cascade en: {CASCADE_PATH}")

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise SystemExit(f"[ERROR] No se pudo cargar el cascade desde: {CASCADE_PATH}")

latest = {
    "frame": None,
    "faces": []
}

# ==========================
# Hilo de captura
# ==========================
def grabber():
    """Lee frames continuamente y mantiene el último disponible."""
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.03)
            continue
        latest["frame"] = frame

t_grab = threading.Thread(target=grabber, daemon=True)
t_grab.start()

# ==========================
# Detección de rostros
# ==========================
def detect_faces(gray_img):
    faces = face_cascade.detectMultiScale(
        gray_img,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=(MIN_SIZE, MIN_SIZE),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces

def annotate_faces(frame):
    """Devuelve una copia del frame con cajas alrededor de rostros."""
    if frame is None:
        return None, []
    # Convertimos a gris (Haar trabaja en gris)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)

    out = frame.copy()
    for (x, y, w, h) in faces:
        # Caja
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Etiqueta simple
        cv2.putText(out, "Face", (x, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    cv2.LINE_AA)
    return out, faces

# ==========================
# Generadores MJPEG
# ==========================
def gen_mjpeg_raw():
    while True:
        frame = latest["frame"]
        if frame is None:
            time.sleep(0.02)
            continue
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buf.tobytes() + b"\r\n")

def gen_mjpeg_faces():
    while True:
        frame = latest["frame"]
        if frame is None:
            time.sleep(0.02)
            continue
        annotated, faces = annotate_faces(frame)
        if annotated is None:
            time.sleep(0.02)
            continue
        ok, buf = cv2.imencode(".jpg", annotated)
        if not ok:
            continue
        # Guardamos último resultado (opcional, para /health)
        latest["faces"] = [tuple(map(int, f)) for f in faces]
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buf.tobytes() + b"\r\n")

# ==========================
# API Flask
# ==========================
app = Flask(__name__)

@app.route("/")
def root():
    return "OK - usa /view (raw) o /view_faces (con detección)"

@app.route("/health")
def health():
    has_frame = latest["frame"] is not None
    faces = latest.get("faces", [])
    return jsonify({
        "stream_url": STREAM_URL,
        "cascade_path": CASCADE_PATH,
        "has_frame": has_frame,
        "faces_detected_last": len(faces),
        "faces_boxes": faces[:10]  # muestra hasta 10 para no saturar
    })

@app.route("/view")
def view_raw():
    return Response(gen_mjpeg_raw(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/view_faces")
def view_faces():
    return Response(gen_mjpeg_faces(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ==========================
# Main
# ==========================
if __name__ == "__main__":
    # Servimos en 0.0.0.0:8080 para exponer desde el contenedor
    app.run(host="0.0.0.0", port=8080, threaded=True)
