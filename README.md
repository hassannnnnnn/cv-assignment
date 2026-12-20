
Small object detection with YOLOv8: pretrained baseline vs model fine-tuned on VisDrone

RESULT (1,610 test-dev images, 6 shared classes)
                 Precision  Recall  mAP@0.5  mAP@0.5:0.95  Time (ms)  FPS
  Baseline         0.203    0.067    0.053      0.030        58.9     17.0
  Fine-tuned       0.306    0.214    0.186      0.106        57.4     17.4

FILES
  small_object_detection_yolov8.ipynb   complete code with all outputs
  best.pt                               fine-tuned weights (epoch 9 of 10)
  yolov8n.pt                            pretrained weights (the baseline)
  demo_video.mp4                        18-second real-time demo
  realtime_demo_lite.py                 webcam demo used for demo_video.mp4 (no PyTorch needed)
  best.onnx                             best.pt exported to ONNX (same weights), used by realtime_demo_lite.py
  realtime_demo.py                      the same webcam demo using best.pt directly
  training/                             args.yaml (all training settings), visdrone.yaml, per-epoch log
  results/                              result tables (CSV), graphs, detection images, lists of the images in each split
  requirements.txt                      library versions

DATASET
  VisDrone2019-DET, https://github.com/VisDrone/VisDrone-Dataset
  The notebook downloads it (about 2 GB) from the Ultralytics mirror on GitHub into data/raw.
  Train:       1,000 images, random subset (seed 42) of 6,471
  Validation:    200 images, random subset (seed 42) of 548; used only to choose the best epoch
  Test:        all 1,610 images of test-dev; never used for training or model selection

PREPROCESSING
  - Boxes converted from (left, top, width, height) to normalised YOLO format.
  - Rows with score 0, category 0 (ignored region) or category 11 (others) are not training objects.
  - Images letterboxed to 640 x 640 by Ultralytics.
  - For scoring, both models are mapped to 6 shared classes: person, bicycle, car, truck, bus, motorcycle.
    Tricycles are left out because COCO has no such class.

TRAINING
  YOLOv8n, 10 epochs, batch 8, 640 px, AdamW, learning rate 0.001 (linear decay), seed 42, all layers trained.

ENVIRONMENT
  Python 3.13.18, PyTorch 2.16.0, Ultralytics 8.4.245, Linux, 2-thread Intel Xeon CPU at 2.1 GHz, no GPU.
  Training took 77 minutes; the whole notebook took about 85 minutes.

HOW TO REPRODUCE
  1. pip install -r requirements.txt
  2. Open small_object_detection_yolov8.ipynb and run all cells.
     Small differences are possible on other hardware. Images cached in RAM can also make training slightly non-deterministic.
  3. For better results on a GPU, set in the first code cell:
       TRAIN_IMAGES = None, VAL_IMAGES = None, EPOCHS = 50, BATCH = 16
     The numbers will then differ from those in the report.

REAL-TIME DEMO
  demo_video.mp4 is a live webcam feed pointed at drone traffic footage playing on a phone (about 7.5 FPS on a laptop).
  It was recorded with: python realtime_demo_lite.py
  python realtime_demo.py               webcam 0, records 18 seconds to demo_video.mp4
  python realtime_demo.py --source 1    another camera, or a stream URL
  Press q to stop early. The model was trained on views from above, so point the camera at a street
  from an upper floor or a roof. It is not meant for faces or people close to the camera.
