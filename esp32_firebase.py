import os, time, pickle
import datetime as dt
from collections import deque

import cv2
import numpy as np
import requests
import face_recognition

import firebase_admin
from firebase_admin import credentials, firestore

from config import (
    ESP32_STREAM_URL, ESP32_SNAPSHOT_URL, CAMERA_ID,
    FIREBASE_KEY_PATH,
    MATCH_TOLERANCE, DEBOUNCE_SECONDS, DATASET_PATH
)

# ---------------- Firebase (Firestore only) ----------------
if not firebase_admin._apps:
    cred = credentials.Certificate(FIREBASE_KEY_PATH)
    firebase_admin.initialize_app(cred)
db = firestore.client()

# ---------------- Load encodings from your .npy datasets (100x100 BGR) ----------------
AUG_ROT_ANGLES = [-15, 15]

def augment_face_crop(rgb_crop):
    variants = [rgb_crop, cv2.flip(rgb_crop, 1)]
    h, w = rgb_crop.shape[:2]
    center = (w // 2, h // 2)
    for angle in AUG_ROT_ANGLES:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(rgb_crop, M, (w, h))
        variants.append(rot)
        variants.append(cv2.flip(rot, 1))
    return variants

def build_encodings_from_npy(dataset_path=DATASET_PATH):
    known_encs, known_names = [], []
    for fn in os.listdir(dataset_path):
        if not fn.lower().endswith(".npy"):
            continue
        name = fn[:-4]
        raw = np.load(os.path.join(dataset_path, fn))
        if raw.size == 0:
            continue
        per_person = []
        for flat in raw:
            face_bgr = flat.reshape(100, 100, 3)
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            for var in augment_face_crop(rgb):
                h, w = var.shape[:2]
                encs = face_recognition.face_encodings(var, [(0, w, h, 0)])
                if encs:
                    per_person.append(encs[0])
        if per_person:
            encs_arr = np.stack(per_person)
            known_encs.append(encs_arr)
            known_names.append(name)
            print(f"[enc] {name}: {encs_arr.shape[0]} embeddings")
    if not known_encs:
        raise SystemExit("No encodings built. Ensure data/*.npy exist (from face_collect.py).")
    return known_encs, known_names

KNOWN_ENCS, KNOWN_NAMES = build_encodings_from_npy()

def per_person_thresholds(enc_list, base_mult=1.5):
    out = []
    for encs in enc_list:
        dists = []
        for i in range(len(encs)):
            for j in range(i+1, len(encs)):
                dists.append(np.linalg.norm(encs[i] - encs[j]))
        if dists:
            d = np.array(dists)
            out.append(float(d.mean() + base_mult * d.std()))
        else:
            out.append(0.5)
    return out

PERSON_THRESH = per_person_thresholds(KNOWN_ENCS)

def recognize_face(face_encoding):
    best_name = "Unknown"
    best_dist = float("inf")
    best_idx = -1
    for idx, (name, encs) in enumerate(zip(KNOWN_NAMES, KNOWN_ENCS)):
        dists = np.linalg.norm(encs - face_encoding, axis=1)
        m = float(np.min(dists))
        if m < best_dist:
            best_dist, best_name, best_idx = m, name, idx
    if best_idx >= 0:
        if best_dist <= MATCH_TOLERANCE and best_dist < PERSON_THRESH[best_idx]:
            return best_name, best_dist, PERSON_THRESH[best_idx]
        return "Unknown", best_dist, PERSON_THRESH[best_idx]
    return "Unknown", best_dist, None

# ---------------- ESP32 stream helpers ----------------
def frames_from_esp32():
    # Try MJPEG stream first
    cap = cv2.VideoCapture(ESP32_STREAM_URL)
    if cap.isOpened():
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
        cap.release()

    # Fallback: snapshot polling
    sess = requests.Session()
    while True:
        try:
            r = sess.get(ESP32_SNAPSHOT_URL, timeout=3)
            img = np.frombuffer(r.content, np.uint8)
            frame = cv2.imdecode(img, cv2.IMREAD_COLOR)
            if frame is not None:
                yield frame
        except Exception as e:
            print("[snap] err:", e)
        time.sleep(0.2)

# ---------------- Firestore write ----------------
def write_alert(label, dist, box):
    doc = {
        "label": label,
        "distance": float(dist) if dist is not None else None,
        "confidence": float(1.0 - dist) if dist is not None else None,
        "bbox": {"top": int(box[0]), "right": int(box[1]),
                 "bottom": int(box[2]), "left": int(box[3])},
        "camera_id": CAMERA_ID,
        "stream_url": ESP32_STREAM_URL,
        "created_at": dt.datetime.utcnow().isoformat() + "Z",
        "ts": firestore.SERVER_TIMESTAMP,
    }
    db.collection("alerts").add(doc)
    print(f"[FIREBASE] {label}  dist={dist:.3f}")

# ---------------- Main loop ----------------
def main():
    print("[run] ESP32 stream:", ESP32_STREAM_URL)
    last_seen = {}  # debounce per label
    for frame in frames_from_esp32():
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")  # fast; use 'cnn' if needed
        if not boxes:
            continue
        encs = face_recognition.face_encodings(rgb, boxes)
        for box, enc in zip(boxes, encs):
            name, dist, thresh = recognize_face(enc)
            if name == "Unknown":
                continue
            now = time.time()
            if name in last_seen and now - last_seen[name] < DEBOUNCE_SECONDS:
                continue
            last_seen[name] = now
            write_alert(name, dist, box)
            print(f"[HIT] {name}  dist={dist:.3f}")

        # Optional local preview:
        # for (t,r,b,l) in boxes: cv2.rectangle(frame, (l,t), (r,b), (0,255,0), 2)
        # cv2.imshow("ESP32", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'): break

if __name__ == "__main__":
    main()
