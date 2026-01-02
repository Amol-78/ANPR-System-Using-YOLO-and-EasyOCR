# 🚗 Automatic Number Plate Recognition (ANPR)

This project performs real-time Automatic Number Plate Recognition (ANPR) from videos using a YOLO-based license plate detector and EasyOCR for text recognition.

---


Objective

To detect vehicle number plates from videos using a YOLO object detection model, recognize the plate text using OCR, display results in real time with zoomed overlays, and store validated plate numbers into a CSV file.

🔹 Key Features

🚗 Real-time license plate detection (YOLO)

🔍 Zoomed-in license plate preview

🧠 Immediate OCR text display (partial & full)

✅ Plate text stabilization

📄 CSV logging of only valid plate numbers

⚡ Optimized for fast video playback

🖥️ Auto-resized display window

🎯 High accuracy filtering using regex validation

🔹 Technologies Used
Component	Technology
Programming Language	Python 3.9+
Object Detection	YOLO (Ultralytics)
OCR	EasyOCR
Computer Vision	OpenCV
Data Logging	CSV
Hardware	CPU / GPU (optional)
🔹 Input

Video file containing vehicles

Trained YOLO license plate detection model (.pt)

🔹 Output

Annotated output video

Zoomed license plate overlay

Real-time OCR text display

CSV file containing detected plate numbers

Performance Optimization

OCR runs every N frames (OCR_INTERVAL)

YOLO runs on resized frames

OCR cache used for instant display

CSV logging only on verified plates

## 📂 Project Structure

ANPR_Project/
│
├── main.py
├── config.py
├── requirements.txt
├── output_ANPR.mp4
├── plates.csv
│
├── utils/
│   ├── video_utils.py
│   ├── ocr_utils.py
│   ├── stabilization.py
│   └── csv_logger.py
│
└── models/
    └── license_plate_best.pt
