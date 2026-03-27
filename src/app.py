from flask import Flask, render_template, Response
import cv2
import torch
import json

from model import DETR
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
import albumentations as A
from albumentations.pytorch import ToTensorV2

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
model = DETR(num_classes=5)
model.load_pretrained('checkpoints/final_299_model.pt')
model.eval()

CLASSES = get_classes()
COLORS  = get_colors()

transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(),
    ToTensorV2()
])

cap = cv2.VideoCapture(0)

# ---------------- SHARED STATE ----------------
# generate_frames() writes here — /detect just reads it (no cap conflict)
latest_detections = []


# ---------------- CAMERA LOOP ----------------
def generate_frames():
    global latest_detections

    while True:
        success, frame = cap.read()
        if not success:
            break

        image = transform(image=frame)["image"]
        image = torch.unsqueeze(image, 0)

        outputs = model(image)

        probs  = outputs["pred_logits"].softmax(-1)[0, :, :-1]
        boxes  = outputs["pred_boxes"][0]
        scores, labels = probs.max(-1)

        h, w, _ = frame.shape

        # Build detections list and update global
        frame_detections = []
        for i in range(len(scores)):
            if scores[i] > 0.5:
                box = rescale_bboxes(boxes[i], (w, h))
                x1, y1, x2, y2 = box.tolist()
                cls = int(labels[i])

                frame_detections.append({
                    "class":      CLASSES[cls],
                    "confidence": round(float(scores[i]), 3)
                })

                cv2.rectangle(frame,
                              (int(x1), int(y1)),
                              (int(x2), int(y2)),
                              COLORS[cls], 2)

                cv2.putText(frame,
                            f"{CLASSES[cls]} {scores[i]:.2f}",
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2)

        # Update shared state — /detect will read this
        latest_detections = frame_detections

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/detect")
def detect():
    # Simply return latest_detections — no cap.read() here, no conflict
    return json.dumps({"detections": latest_detections})


if __name__ == "__main__":
    app.run(debug=True)
