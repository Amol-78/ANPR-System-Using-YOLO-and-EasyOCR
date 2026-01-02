import cv2
import re

plate_pattern = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")

def correct_plate_format(text):
    num_to_alpha = {"0": "O", "1": "I", "5": "S", "8": "B"}
    alpha_to_num = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8"}

    text = text.upper().replace(" ", "")
    if len(text) != 7:
        return ""

    out = []
    for i, ch in enumerate(text):
        if i < 2 or i >= 4:
            out.append(num_to_alpha.get(ch, ch) if ch.isdigit() else ch)
        else:
            out.append(alpha_to_num.get(ch, ch) if ch.isalpha() else ch)

    return "".join(out)

def recognize_plate(plate_crop, reader):
    if plate_crop.size == 0:
        return ""

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    resized = cv2.resize(thresh, None, fx=2, fy=2,
                          interpolation=cv2.INTER_CUBIC)

    try:
        result = reader.readtext(
            resized,
            detail=0,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        if result:
            candidate = correct_plate_format(result[0])
            if plate_pattern.match(candidate):
                return candidate
    except:
        pass

    return ""
