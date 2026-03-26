import cv2
import torch
from torch import load
from model import DETR
import albumentations as A
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
from utils.logger import get_logger
from utils.rich_handlers import DetectionHandler
from albumentations.pytorch import ToTensorV2
import time


# Initialize logger and handlers
logger = get_logger("realtime")
detection_handler = DetectionHandler()

logger.print_banner()
logger.realtime("Initializing real-time sign language detection...")

# Transforms
transforms = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.456],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# Model
model = DETR(num_classes=3)
model.eval()
model.load_pretrained('checkpoints/90_model.pt')

CLASSES = get_classes()
COLORS = get_colors()

logger.realtime("Starting camera capture...")
cap = cv2.VideoCapture(0)

# FPS tracking
frame_count = 0
fps_start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to read frame from camera")
        break

    # Inference timing
    inference_start = time.time()

    transformed = transforms(image=frame)
    result = model(torch.unsqueeze(transformed['image'], dim=0))

    inference_time = (time.time() - inference_start) * 1000

    probabilities = result['pred_logits'].softmax(-1)[:, :, :-1]
    max_probs, max_classes = probabilities.max(-1)

    keep_mask = max_probs > 0.5
    batch_indices, query_indices = torch.where(keep_mask)

    bboxes = rescale_bboxes(
        result['pred_boxes'][batch_indices, query_indices, :],
        (frame.shape[1], frame.shape[0])
    )

    classes = max_classes[batch_indices, query_indices]
    probas = max_probs[batch_indices, query_indices]

    detections = []

    for bclass, bprob, bbox in zip(classes, probas, bboxes):

        bclass_idx = int(bclass.item())
        bprob_val = float(bprob.item())

        x1, y1, x2, y2 = bbox.tolist()

        # Save detection
        detections.append({
            "class": CLASSES[bclass_idx],
            "confidence": bprob_val,
            "bbox": [x1, y1, x2, y2]
        })

        # ===============================
        # DRAW BOX (clean)
        # ===============================
        color = COLORS[bclass_idx]

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            1
        )

        # Label text
        frame_text = f"{CLASSES[bclass_idx]} - {round(bprob_val, 2)}"

        # Get text size
        (text_w, text_h), _ = cv2.getTextSize(
            frame_text,
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            1
        )

        # Auto-fit background box (NO huge box anymore)
        cv2.rectangle(
            frame,
            (int(x1), int(y1) - text_h - 10),
            (int(x1) + text_w + 10, int(y1)),
            color,
            -1
        )

        # Put text
        cv2.putText(
            frame,
            frame_text,
            (int(x1) + 5, int(y1) - 5),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # ===============================
    # FPS LOGGING (FIXED INDENTATION)
    # ===============================
    frame_count += 1

    if frame_count % 30 == 0:
        elapsed_time = time.time() - fps_start_time
        fps = 30 / elapsed_time

        if detections:
            detection_handler.log_detections(detections, frame_id=frame_count)

        detection_handler.log_inference_time(inference_time, fps)

        fps_start_time = time.time()

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        logger.realtime("Stopping real-time detection...")
        break

cap.release()
cv2.destroyAllWindows()