# --- ESP32 stream ---
ESP32_IP = "192.168.1.45"           # <-- put the IP your friend sees in Serial Monitor
ESP32_STREAM_URL = f"http://{ESP32_IP}:81/stream"   # MJPEG
ESP32_SNAPSHOT_URL = f"http://{ESP32_IP}/capture"   # fallback

CAMERA_ID = "gate-01"

# --- Firebase ---
FIREBASE_KEY_PATH = "firebase-key.json"
FIREBASE_BUCKET   = "face-detection-721c7.appspot.com"

# --- Recognition ---
MATCH_TOLERANCE   = 0.45   # lower = stricter (0.38–0.42 is pretty strict)
DEBOUNCE_SECONDS  = 10     # don’t spam same person repeatedly
DATASET_PATH      = "./data"  # where your .npy files live
