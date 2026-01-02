import csv
import os
from datetime import datetime

def init_csv(csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "plate_number",
                "confidence",
                "frame_no",
                "source"
            ])

def save_plate(csv_path, plate, confidence, frame_no, source="video"):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            plate,
            round(confidence, 3),
            frame_no,
            source
        ])
