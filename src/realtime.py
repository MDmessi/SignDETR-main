import cv2
import torch
import threading
import time
import pyttsx3

from model import DETR
import albumentations as A
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
from utils.logger import get_logger
from utils.rich_handlers import DetectionHandler
from albumentations.pytorch import ToTensorV2


# ── TTS SETUP ──────────────────────────────────────────────
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)    # speaking speed
tts_engine.setProperty('volume', 1.0)  # volume 0.0 - 1.0

voice_enabled    = False   # start with voice OFF — press V to toggle
last_spoken      = ''
last_spoken_time = 0.0
SPEAK_COOLDOWN   = 2.0     # seconds before same word can be spoken again

def speak(text):
    """Speak detected class in a background thread — non-blocking."""
    global last_spoken, last_spoken_time
    if not voice_enabled:
        return
    now = time.time()
    if text == last_spoken and (now - last_spoken_time) < SPEAK_COOLDOWN:
        return
    last_spoken      = text
    last_spoken_time = now

    def _run():
        tts_engine.say(text)
        tts_engine.runAndWait()

    threading.Thread(target=_run, daemon=True).start()


# ── LOGGER & HANDLERS ──────────────────────────────────────
logger = get_logger("realtime")
detection_handler = DetectionHandler()

logger.print_banner()
logger.realtime("Initializing real-time sign language detection...")

# ── TRANSFORMS ─────────────────────────────────────────────
transforms = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.456],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

# ── MODEL ──────────────────────────────────────────────────
model = DETR(num_classes=5)
model.eval()
model.load_pretrained('checkpoints/final_299_model.pt')

CLASSES = get_classes()
COLORS  = get_colors()

logger.realtime("Starting camera capture...")
logger.realtime("Press  V  to toggle voice ON/OFF  |  Press  Q  to quit")

cap = cv2.VideoCapture(0)

frame_count    = 0
fps_start_time = time.time()

# ── MAIN LOOP ──────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to read frame from camera")
        break

    inference_start = time.time()

    transformed   = transforms(image=frame)
    result        = model(torch.unsqueeze(transformed['image'], dim=0))
    inference_time = (time.time() - inference_start) * 1000

    probabilities          = result['pred_logits'].softmax(-1)[:, :, :-1]
    max_probs, max_classes = probabilities.max(-1)

    keep_mask                    = max_probs > 0.5
    batch_indices, query_indices = torch.where(keep_mask)

    bboxes = rescale_bboxes(
        result['pred_boxes'][batch_indices, query_indices, :],
        (frame.shape[1], frame.shape[0])
    )

    classes = max_classes[batch_indices, query_indices]
    probas  = max_probs[batch_indices, query_indices]

    detections = []

    for bclass, bprob, bbox in zip(classes, probas, bboxes):
        bclass_idx = int(bclass.item())
        bprob_val  = float(bprob.item())
        x1, y1, x2, y2 = bbox.tolist()

        detections.append({
            "class":      CLASSES[bclass_idx],
            "confidence": bprob_val,
            "bbox":       [x1, y1, x2, y2]
        })

        # ── Speak the detected class ──
        speak(CLASSES[bclass_idx])

        # ── Draw bounding box ──
        color = COLORS[bclass_idx]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)

        # Label text
        frame_text = f"{CLASSES[bclass_idx]} - {round(bprob_val, 2)}"
        (text_w, text_h), _ = cv2.getTextSize(
            frame_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1
        )

        # Background box behind text
        cv2.rectangle(
            frame,
            (int(x1), int(y1) - text_h - 10),
            (int(x1) + text_w + 10, int(y1)),
            color, -1
        )

        cv2.putText(
            frame, frame_text,
            (int(x1) + 5, int(y1) - 5),
            cv2.FONT_HERSHEY_DUPLEX, 0.6,
            (255, 255, 255), 1, cv2.LINE_AA
        )

    # ── Voice status overlay on frame ──
    voice_status = "VOICE: ON  [V]" if voice_enabled else "VOICE: OFF [V]"
    voice_color  = (0, 220, 120) if voice_enabled else (80, 80, 80)
    cv2.putText(
        frame, voice_status,
        (10, 28),
        cv2.FONT_HERSHEY_DUPLEX, 0.6,
        voice_color, 1, cv2.LINE_AA
    )

    # ── FPS & logging every 30 frames ──
    frame_count += 1
    if frame_count % 30 == 0:
        elapsed_time = time.time() - fps_start_time
        fps = 30 / elapsed_time
        if detections:
            detection_handler.log_detections(detections, frame_id=frame_count)
        detection_handler.log_inference_time(inference_time, fps)
        fps_start_time = time.time()

    cv2.imshow("SignSense — Real-Time Detection", frame)

    # ── Key handling ──
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        logger.realtime("Stopping real-time detection...")
        break

    elif key == ord('v'):
        voice_enabled = not voice_enabled
        state = "ON" if voice_enabled else "OFF"
        logger.realtime(f"Voice turned {state}")
        if not voice_enabled:
            tts_engine.stop()

cap.release()
cv2.destroyAllWindows()