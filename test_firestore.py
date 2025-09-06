# save as test_firestore.py
import firebase_admin, datetime as dt
from firebase_admin import credentials, firestore

cred = credentials.Certificate("firebase-key.json")
firebase_admin.initialize_app(cred)

db = firestore.client()
db.collection("alerts").add({
    "label": "SMOKE_TEST",
    "distance": 0.0,
    "confidence": 1.0,
    "camera_id": "local",
    "created_at": dt.datetime.utcnow().isoformat() + "Z",
})
print("Wrote test doc to Firestore ✔")
