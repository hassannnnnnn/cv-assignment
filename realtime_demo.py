"""Real-time detection demo for the fine-tuned YOLOv8n model (Assignment 2, section 5).

  python realtime_demo.py                      webcam 0, records 18 s to demo_video.mp4
  python realtime_demo.py --source 1           another camera
  python realtime_demo.py --source rtsp://...  phone or IP camera stream

Press q to stop early.
"""
import argparse
import time

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="best.pt")
ap.add_argument("--source", default="0", help="camera number, stream URL or video file")
ap.add_argument("--seconds", type=float, default=18, help="recording length (assignment: 15 to 20 s)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--out", default="demo_video.mp4")
ap.add_argument("--no-show", action="store_true", help="record without opening a window")
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
ok, frame = cap.read()
if not ok:
    raise SystemExit(f"Cannot read from source {a.source!r}. Try --source 1, or close other apps that use the camera.")
model.predict(frame, imgsz=a.imgsz, verbose=False)  # warm-up, so the first FPS value is realistic

OUT_FPS = 20
h, w = frame.shape[:2]
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (w, h))
start, written, fps, frames = time.time(), 0, 0.0, 0

while time.time() - start < a.seconds:
    t = time.time()
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
    view = result.plot(line_width=2)  # boxes, class labels and confidence scores

    now = 1 / max(time.time() - t, 1e-6)
    fps = now if fps == 0 else 0.9 * fps + 0.1 * now
    text = f"FPS {fps:.1f}   objects {len(result.boxes)}"
    cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    # Repeat frames as needed so that the video plays at real speed on slow computers.
    due = int((time.time() - start) * OUT_FPS) + 1
    while written < due:
        writer.write(view)
        written += 1
    frames += 1
    if not a.no_show:
        cv2.imshow("Fine-tuned YOLOv8n (q to quit)", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
if not a.no_show:
    cv2.destroyAllWindows()
print(f"{a.out}: {written / OUT_FPS:.1f} s, {frames} frames processed, {frames / (time.time() - start):.1f} FPS on average")
