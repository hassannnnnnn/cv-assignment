"""Real-time demo of the fine-tuned YOLOv8n model without PyTorch.

best.onnx holds the same trained weights as best.pt, exported to ONNX. Only opencv-python and numpy are needed.

  python realtime_demo_lite.py               webcam 0, records 18 s to demo_video.mp4
  python realtime_demo_lite.py --source 1    another camera
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
COLORS = [(224, 125, 37), (200, 90, 20), (148, 184, 0), (48, 114, 244), (30, 80, 190),
          (226, 76, 106), (120, 160, 60), (90, 130, 30), (0, 166, 242), (172, 127, 238)]
SIZE = 640

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=str(Path(__file__).with_name("best.onnx")))
ap.add_argument("--source", default="0")
ap.add_argument("--seconds", type=float, default=18)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--out", default="demo_video.mp4")
ap.add_argument("--no-show", action="store_true")
a = ap.parse_args()

# Read the bytes ourselves, so folder names with spaces or special letters cannot cause trouble.
net = cv2.dnn.readNetFromONNX(np.fromfile(a.weights, np.uint8))


def detect(img):
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, (SIZE, SIZE), swapRB=True))
    p = net.forward()[0].T  # one row per candidate: cx, cy, w, h, 10 class scores
    cls = p[:, 4:].argmax(1)
    score = p[np.arange(len(p)), 4 + cls]
    keep = score >= a.conf
    p, cls, score = p[keep], cls[keep], score[keep]
    if not len(p):
        return []
    xy = (p[:, :2] - p[:, 2:4] / 2 - [px, py]) / r
    boxes = np.hstack([xy, p[:, 2:4] / r])
    shifted = boxes.copy()
    shifted[:, 0] += cls * 10000  # NMS within each class
    idx = np.array(cv2.dnn.NMSBoxes(shifted.tolist(), score.tolist(), a.conf, 0.7)).reshape(-1)
    return [(boxes[i], int(cls[i]), float(score[i])) for i in idx]


cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
ok, frame = cap.read()
if not ok:
    raise SystemExit(f"Cannot read from source {a.source!r}. Try --source 1, or close other apps that use the camera.")
detect(frame)

OUT_FPS = 20
h, w = frame.shape[:2]
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (w, h))
start, written, fps, frames = time.time(), 0, 0.0, 0
while time.time() - start < a.seconds:
    t = time.time()
    ok, frame = cap.read()
    if not ok:
        break
    found = detect(frame)
    for (x, y, bw, bh), c, s in found:
        x1, y1, x2, y2 = int(x), int(y), int(x + bw), int(y + bh)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[c], 2)
        label = f"{NAMES[c]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1, th + 6)
        cv2.rectangle(frame, (x1, top - th - 6), (x1 + tw + 4, top), COLORS[c], -1)
        cv2.putText(frame, label, (x1 + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    now = 1 / max(time.time() - t, 1e-6)
    fps = now if fps == 0 else 0.9 * fps + 0.1 * now
    text = f"FPS {fps:.1f}   objects {len(found)}"
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    due = int((time.time() - start) * OUT_FPS) + 1
    while written < due:
        writer.write(frame)
        written += 1
    frames += 1
    if not a.no_show:
        cv2.imshow("Fine-tuned YOLOv8n (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
writer.release()
if not a.no_show:
    cv2.destroyAllWindows()
print(f"{a.out}: {written / OUT_FPS:.1f} s, {frames} frames processed, {frames / (time.time() - start):.1f} FPS on average")
