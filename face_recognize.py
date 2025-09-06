import os
import cv2
import numpy as np
import face_recognition
from collections import deque

# ---------- RESULT CARD LOADING ----------
def load_card(path, size=(250, 350)):
    img = cv2.imread(path)
    if img is None:
        print(f"⚠️ Warning: card image '{path}' not found or failed to load.")
        return None
    return cv2.resize(img, size)

match_card = load_card("found.png")         # known face
no_match_card = load_card("not_found.png")  # unknown face

# Fallback placeholders if cards missing
if match_card is None:
    match_card = np.full((350, 250, 3), (0, 200, 0), dtype=np.uint8)
    cv2.putText(match_card, "MATCH", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
if no_match_card is None:
    no_match_card = np.full((350, 250, 3), (0, 0, 255), dtype=np.uint8)
    cv2.putText(no_match_card, "NO MATCH", (5, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

# ---------- SMOOTHING SETUP ----------
SMOOTH_WINDOW = 5
history = deque(maxlen=SMOOTH_WINDOW)  # for label smoothing only

# ---------- CONFIG ----------
DATASET_PATH = "./data/"
DETECTION_MODEL = "cnn"  # "hog" is faster; "cnn" more robust to angles
BASE_THRESHOLD_MULTIPLIER = 1.5
AUG_ROT_ANGLES = [-15, 15]
# ----------------------------

def augment_face_crop(rgb_crop):
    variants = [rgb_crop, cv2.flip(rgb_crop, 1)]
    h, w = rgb_crop.shape[:2]
    center = (w // 2, h // 2)
    for angle in AUG_ROT_ANGLES:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(rgb_crop, M, (w, h))
        variants.append(rotated)
        variants.append(cv2.flip(rotated, 1))
    return variants

# 1. LOAD / PREPARE KNOWN EMBEDDINGS PER PERSON
known_encodings = []
known_names = []
person_thresholds = []

for fn in os.listdir(DATASET_PATH):
    if not fn.lower().endswith(".npy"):
        continue
    person_name = fn[:-4]
    raw = np.load(os.path.join(DATASET_PATH, fn))
    if raw.size == 0:
        continue

    per_person_embs = []
    for flat in raw:
        face_bgr = flat.reshape(100, 100, 3)
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        for variant in augment_face_crop(rgb):
            h, w = variant.shape[:2]
            encs = face_recognition.face_encodings(variant, [(0, w, h, 0)])
            if encs:
                per_person_embs.append(encs[0])

    if not per_person_embs:
        print(f"[WARN] no usable embeddings for {person_name}, skipping.")
        continue

    per_person_embs = np.stack(per_person_embs)
    known_encodings.append(per_person_embs)
    known_names.append(person_name)
    print(f"[INFO] loaded {per_person_embs.shape[0]} embeddings for {person_name}")

# compute adaptive thresholds
for encs in known_encodings:
    dists = []
    for i in range(len(encs)):
        for j in range(i + 1, len(encs)):
            dists.append(np.linalg.norm(encs[i] - encs[j]))
    if dists:
        dists = np.array(dists)
        thresh = dists.mean() + BASE_THRESHOLD_MULTIPLIER * dists.std()
    else:
        thresh = 0.5
    person_thresholds.append(thresh)

if not known_encodings:
    print("ERROR: No valid encodings.")
    exit()

print("Per-person thresholds:", {n: f"{t:.3f}" for n, t in zip(known_names, person_thresholds)})

def recognize(face_encoding):
    best_name = "Unknown"
    best_dist = float("inf")
    best_idx = -1
    for idx, (name, encs) in enumerate(zip(known_names, known_encodings)):
        dists = np.linalg.norm(encs - face_encoding, axis=1)
        min_d = np.min(dists)
        if min_d < best_dist:
            best_dist = min_d
            best_name = name
            best_idx = idx
    if best_idx >= 0 and best_dist < person_thresholds[best_idx]:
        return best_name, best_dist, person_thresholds[best_idx]
    return "Unknown", best_dist, person_thresholds[best_idx] if best_idx >= 0 else None

# 2. LIVE CAMERA LOOP
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: cannot open camera")
    exit()

print("Starting live recognition. Press 'q' to quit.")

last_raw_name = "Unknown"

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb_frame, model=DETECTION_MODEL)

    raw_name_for_card = None
    face_present = False

    if locations:
        encodings = face_recognition.face_encodings(rgb_frame, locations)
        for (top, right, bottom, left), face_encoding in zip(locations, encodings):
            face_present = True
            name, dist, thresh = recognize(face_encoding)

            # smoothing for display label
            history.append(name)
            smoothed_name = max(set(history), key=history.count)

            # keep last raw name for card when no detection
            raw_name_for_card = name
            last_raw_name = name

            # debug
            if dist is not None and thresh is not None:
                print(f"[DEBUG] raw='{name}' smoothed='{smoothed_name}' dist={dist:.3f} thresh={thresh:.3f}")
            else:
                print(f"[DEBUG] raw='{name}' smoothed='{smoothed_name}' dist={dist} thresh={thresh}")

            # draw face rectangle + label
            label = smoothed_name
            if dist is not None and thresh is not None:
                label += f" {dist:.2f}/{thresh:.2f}"
            elif dist is not None:
                label += f" {dist:.2f}"

            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, label, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    # choose card: prefer current raw if face present else fallback to last seen
    card_name = raw_name_for_card if face_present and raw_name_for_card is not None else last_raw_name
    if card_name != "Unknown":
        display_card = match_card
    else:
        display_card = no_match_card

    # compose side panel
    h_frame, _ = frame.shape[:2]
    if display_card is not None:
        card_h, card_w = display_card.shape[:2]
        scale = h_frame / card_h
        new_w = int(card_w * scale)
        resized_card = cv2.resize(display_card, (new_w, h_frame))
    else:
        resized_card = np.zeros((h_frame, 250, 3), dtype=np.uint8)

    composite = np.hstack([frame, resized_card])
    cv2.imshow("Face Recognition", composite)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
