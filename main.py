from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import load
from pathlib import Path


app = FastAPI(title="Complaint Urgency API")


ARTIFACTS_DIR = Path(".") 
vectorizer = load(ARTIFACTS_DIR / "tfidf.joblib")
clf = load(ARTIFACTS_DIR / "rf_urgency.joblib")

# Request/Response models
class ComplaintRequest(BaseModel):
    complaint: str

class PredictionResponse(BaseModel):
    urgency: str

# Keywords for direct override (Safety first)
EMERGENCY_KEYWORDS = [
    "bleeding", "hemorrhage", "chest pain", "heart attack", "unconscious", 
    "fainted", "stroke", "seizure", "difficulty breathing", "shortness of breath",
    "choking", "poison", "suicide", "suicidal", "severe injury"
]

URGENT_KEYWORDS = [
    "fever", "fracture", "broken", "severe pain", "vomiting", "dehydration",
    "infection", "burn", "deep cut", "intense pain"
]

@app.post("/predict", response_model=PredictionResponse)
def predict(req: ComplaintRequest):
    text = req.complaint.strip().lower()
    if not text:
        raise HTTPException(status_code=400, detail="Complaint text is empty")

    # 1. Rule-based override for safety
    for kw in EMERGENCY_KEYWORDS:
        if kw in text:
            return PredictionResponse(urgency="Emergency")
            
    for kw in URGENT_KEYWORDS:
        if kw in text:
            return PredictionResponse(urgency="Urgent")

    # 2. Fallback to ML model
    X = vectorizer.transform([text])
    pred = clf.predict(X)[0]
    return PredictionResponse(urgency=pred)
