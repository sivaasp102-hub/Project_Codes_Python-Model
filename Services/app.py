from flask import Flask, request, jsonify
from Main.urgency_handler import UrgencyPredictor
from pathlib import Path

app = Flask(__name__)


predictor = UrgencyPredictor(Path("."))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    if not data or 'complaint' not in data:
        return jsonify({"detail": "Complaint text is missing"}), 400
        
    complaint_text = data['complaint']
    
    try:
        urgency = predictor.predict(complaint_text)
        return jsonify({"urgency": urgency})
    except Exception as e:
        return jsonify({"detail": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=8000)
