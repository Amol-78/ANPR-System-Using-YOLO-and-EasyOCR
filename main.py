import cv2
from ultralytics import YOLO
import easyocr

from config import *
from utils.video_utils import resize_with_aspect_ratio
from utils.ocr_utils import recognize_plate
from utils.stabilization import get_box_id, get_stable_plate
from utils.csv_logger import init_csv, save_plate

# -------- INIT --------
model = YOLO(r"C:\Users\amol\OneDrive\Desktop\ANPR_Project\license_plate_best.pt")

try:
    reader = easyocr.Reader(['en'], gpu=True)
except:
    reader = easyocr.Reader(['en'], gpu=False)

init_csv(CSV_FILE)

cap = cv2.VideoCapture(INPUT_VIDEO)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (int(cap.get(3)), int(cap.get(4)))
)

frame_no = 0
DETECT_W, DETECT_H = 1280, 720
OCR_INTERVAL = 5
saved_plates = set()

# -------- MAIN LOOP --------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_no += 1

    # -------- RESIZE FOR DETECTION --------
    frame_detect = resize_with_aspect_ratio(frame, DETECT_W, DETECT_H)

    results = model(
        frame_detect,
        imgsz=640,
        conf=CONF_THRESH,
        verbose=False
    )

    # -------- SCALE BACK TO ORIGINAL FRAME --------
    scale_x = frame.shape[1] / frame_detect.shape[1]
    scale_y = frame.shape[0] / frame_detect.shape[0]

    for r in results:
        for box in r.boxes:
            conf = box.conf.item()
            if conf < CONF_THRESH:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 🔥 scale coords back
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)

            plate_crop = frame[y1:y2, x1:x2]

            # -------- OCR (RAW + STABLE) --------
            raw_text = ""
            if frame_no % OCR_INTERVAL == 0 and plate_crop.size > 0:
                raw_text = recognize_plate(plate_crop, reader)

            box_id = get_box_id(x1, y1, x2, y2)
            stable_text = get_stable_plate(box_id, raw_text)

            display_text = stable_text if stable_text else raw_text

            # ---------------- BIG ZOOM ----------------
            if plate_crop.size > 0:
                zoom_h, zoom_w = 160, 420
                zoom_plate = cv2.resize(plate_crop, (zoom_w, zoom_h))

                zy1 = max(60, y1 - zoom_h - 70)
                zx1 = max(10, x1)
                zy2 = zy1 + zoom_h
                zx2 = zx1 + zoom_w

                if zy2 <= frame.shape[0] and zx2 <= frame.shape[1]:

                    # Border
                    cv2.rectangle(
                        frame,
                        (zx1 - 4, zy1 - 4),
                        (zx2 + 4, zy2 + 4),
                        (0, 255, 0),
                        4
                    )

                    frame[zy1:zy2, zx1:zx2] = zoom_plate

                    # -------- TEXT ABOVE ZOOM --------
                    if display_text:
                        text_y = zy1 - 15
                        cv2.putText(
                            frame, display_text,
                            (zx1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.6,
                            (0, 0, 0), 5
                        )
                        cv2.putText(
                            frame, display_text,
                            (zx1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.6,
                            (255, 255, 255), 3
                        )

            # ---------------- SMALL PLATE BOX ----------------
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # -------- CSV LOGGING --------
            if stable_text and stable_text not in saved_plates:
                save_plate(CSV_FILE, stable_text, conf, frame_no)
                saved_plates.add(stable_text)

    out.write(frame)
    display = resize_with_aspect_ratio(frame, DISPLAY_W, DISPLAY_H)
    cv2.imshow("ANPR Output", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
