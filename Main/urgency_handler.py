from joblib import load
from pathlib import Path

class UrgencyPredictor:
    EMERGENCY_KEYWORDS = [
        "bleeding", "hemorrhage", "chest pain", "heart attack", "unconscious", 
        "fainted", "stroke", "seizure", "difficulty breathing", "shortness of breath",
        "choking", "poison", "suicide", "suicidal", "severe injury"
    ]
    
    URGENT_KEYWORDS = [
        "fever", "fracture", "broken", "severe pain", "vomiting", "dehydration",
        "infection", "burn", "deep cut", "intense pain"
    ]
 
    def __init__(self, artifacts_dir: Path = Path(".")):
        self.vectorizer = load(artifacts_dir / "tfidf.joblib")
        self.clf = load(artifacts_dir / "rf_urgency.joblib")

    def predict(self, text: str) -> str:
        text = text.strip().lower()
        if not text:
            return "Unknown"

        for kw in self.EMERGENCY_KEYWORDS:
            if kw in text:
                return "Emergency"
                
        for kw in self.URGENT_KEYWORDS:
            if kw in text:
                return "Urgent"

        X = self.vectorizer.transform([text])
        pred = self.clf.predict(X)[0]
        return pred
