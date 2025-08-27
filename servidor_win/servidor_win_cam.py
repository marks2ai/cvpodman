from flask import Flask, Response
import cv2


app = Flask(__name__)
camera = cv2.VideoCapture(0)  # Usa la webcam (cambia a 1 o 2 si es otra)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Codifica el frame como JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            # Devuelve el frame en formato de transmisión MJPEG
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return "<h1>Webcam IP en vivo</h1><img src='/video'>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)

