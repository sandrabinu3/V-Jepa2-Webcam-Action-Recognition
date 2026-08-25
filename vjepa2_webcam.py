import cv2
import torch
import numpy as np
from collections import deque


print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA")

# ── IMPORTANT: Initialize OpenCV window BEFORE importing transformers ─────────
# This prevents GUI freeze on Linux
cv2.namedWindow("V-JEPA2 Action Recognition", cv2.WINDOW_NORMAL)


from transformers import AutoVideoProcessor, VJEPA2ForVideoClassification

# ── 1. Config ─────────────────────────────────────────────────────────────────
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
HF_REPO     = "facebook/vjepa2-vitl-fpc16-256-ssv2"
NUM_FRAMES  = 16    # this model uses 16 frames (fpc16)
FRAME_W     = 256
FRAME_H     = 256
TOP_K       = 1
STRIDE      = 8      # run inference every 8 new frames (sliding window)

print(f" Using device: {DEVICE}")

# ── 2. Load model — NO custom head needed, classification is built-in ─────────
print("Loading V-JEPA2 classification model...")
processor = AutoVideoProcessor.from_pretrained(HF_REPO)
model = VJEPA2ForVideoClassification.from_pretrained(HF_REPO).to(DEVICE).eval()

# Labels come directly from the model config (174 SSv2 classes)
id2label = model.config.id2label
print(f"Model loaded | {len(id2label)} action classes")
print(f"Sample labels: {list(id2label.values())[:5]}")

# ── 3. Overlay UI ─────────────────────────────────────────────────────────────
def draw_overlay(frame, prediction, fps, status="LIVE"):
    h, w = frame.shape[:2]

    if prediction:
        label, prob = prediction
        label = label.replace("_", " ").upper()

        color = (
            (0, 255, 120) if prob > 0.5 else
            (0, 210, 255) if prob > 0.25 else
            (120, 120, 255)
        )

        # Bottom banner
        cv2.rectangle(frame, (0, h - 60), (w, h), (15, 15, 15), -1)
        cv2.putText(
            frame,
            f"  {label}   {prob:.1%}",
            (20, h - 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            color,
            2
        )

    # Top-left FPS + status
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (180, 180, 180),
        2
    )

    return frame
def open_webcam():
    backends = [
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("ANY", cv2.CAP_ANY),
    ]

    indices = [0, 1, 2, 3, 4]

    for backend_name, backend in backends:
        for index in indices:
            print(f"Trying webcam index {index} with backend {backend_name}...")

            cap = cv2.VideoCapture(index, backend)

            if not cap.isOpened():
                cap.release()
                continue

            # Set properties after opening
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)

            ret, frame = cap.read()

            if ret and frame is not None:
                print(f"Webcam opened: index={index}, backend={backend_name}")
                return cap

            cap.release()

    raise RuntimeError(
        "Cannot open webcam. Tried indices 0-4 with DSHOW, MSMF, and CAP_ANY."
    )

# ── 4. Main loop ──────────────────────────────────────────────────────────────
def main():
    
    cap = open_webcam()

    frame_buffer  = deque(maxlen=NUM_FRAMES)
    new_frame_cnt = 0

    last_pred = ("Collecting frames...", 0.0)
    status     = "BUFFERING"

    import time
    fps_timer, fps_cnt, current_fps = time.time(), 0, 0.0

    print(" Webcam running — press Q to quit, S to save screenshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS tracking
        fps_cnt += 1
        if time.time() - fps_timer >= 1.0:
            current_fps = fps_cnt
            fps_cnt     = 0
            fps_timer   = time.time()

        # Prepare frame for buffer: BGR → RGB → resize
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (FRAME_W, FRAME_H))      # H x W x C
        frame_buffer.append(resized)
        new_frame_cnt += 1

        # ── Inference ───────────────────────────────────────────────────────
        if len(frame_buffer) == NUM_FRAMES and new_frame_cnt >= STRIDE:
            new_frame_cnt = 0
            status = "INFERRING..."

            # Stack: T x H x W x C  (processor expects this format)
            clip = np.stack(list(frame_buffer), axis=0)

            # Processor handles normalization + tensor conversion
            inputs = processor(clip, return_tensors="pt").to(DEVICE)

            with torch.no_grad():
                outputs = model(**inputs)

            # outputs.logits shape: [1, 174]
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            top   = torch.topk(probs, TOP_K)


            idx  = top.indices[0].item()
            prob = top.values[0].item()
            last_pred = (id2label[idx], prob)

            status = "LIVE"

            # Console print
            print(f"  {last_pred[0]:40s}  {last_pred[1]:.1%}")

        # Draw and display
        display = draw_overlay(frame.copy(), last_pred, current_fps, status)
        cv2.imshow("V-JEPA2 Action Recognition", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            fname = f"vjepa2_capture_{int(time.time())}.png"
            cv2.imwrite(fname, display)
            print(f" Saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()