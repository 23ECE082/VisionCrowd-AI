from flask import Flask, render_template, jsonify, send_from_directory
import cv2
from ultralytics import YOLO
import threading

app = Flask(__name__)

# Load accurate YOLO model
model = YOLO("yolov8s.pt")

# Open webcam (DirectShow fix for Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not detected")
    exit()

people_count = 0
status = "SAFE"


def camera_processing():
    global people_count, status

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame, conf=0.4)

        people_count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                # Detect ONLY humans
                if cls == 0 and conf > 0.4:
                    people_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)

        # Alert logic (adjust later for real station)
        if people_count >= 10:
            status = "CRITICAL"
        elif people_count >= 5:
            status = "WARNING"
        else:
            status = "SAFE"

        cv2.putText(frame,
                    f"People Count: {people_count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

        # Show only in Python window
        cv2.imshow("Railway Human Detection - Live Feed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/data')
def data():
    return jsonify({
        "people": people_count,
        "status": status
    })


@app.route('/alert_sound.mp3')
def sound():
    return send_from_directory('.', 'alert_sound.mp3')


if __name__ == "__main__":
    t = threading.Thread(target=camera_processing)
    t.daemon = True
    t.start()

    app.run(debug=True, use_reloader=False)