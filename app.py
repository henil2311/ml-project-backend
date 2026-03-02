from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

FEATURE_ORDER = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active"
]

@app.route("/")
def home():
    return "Cardio Disease Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = [float(data[feature]) for feature in FEATURE_ORDER]
        features = np.array(features).reshape(1, -1)

        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]

        return jsonify({
            "prediction": int(prediction),
            "probability": float(probability)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 13000))
#     app.run(host="0.0.0.0", port=port, debug=False)