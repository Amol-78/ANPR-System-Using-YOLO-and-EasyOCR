from collections import defaultdict, deque

plate_history = defaultdict(lambda: deque(maxlen=10))
plate_final = {}

def get_box_id(x1, y1, x2, y2):
    return f"{x1//10}_{y1//10}_{x2//10}_{y2//10}"

def get_stable_plate(box_id, text):
    if text:
        plate_history[box_id].append(text)
        plate_final[box_id] = max(
            set(plate_history[box_id]),
            key=plate_history[box_id].count
        )
    return plate_final.get(box_id, "")
