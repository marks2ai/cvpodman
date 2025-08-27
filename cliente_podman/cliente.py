import os, threading, time
import cv2
from flask import Flask, Response

STREAM_URL = os.getenv("STREAM_URL", "http://127.0.0.1:5000/video")

cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    raise SystemExit(f"No se pudo abrir el stream: {STREAM_URL}")

latest = {"frame": None}

def grabber():
    # Lee frames en bucle y guarda el más reciente
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        latest["frame"] = frame

t = threading.Thread(target=grabber, daemon=True)
t.start()

app = Flask(__name__)

def gen_mjpeg():
    # Sirve MJPEG del último frame disponible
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

@app.route("/view")
def view():
    return Response(gen_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/")
def root():
    return "OK - abre /view para ver el stream"

if __name__ == "__main__":
    # Arranca servidor web dentro del contenedor
    app.run(host="0.0.0.0", port=8080, threaded=True)
