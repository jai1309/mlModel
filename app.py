from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return "PhishGuard ML API running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        features = [
            data["URLLength"],
            data["NoOfSubDomain"],
            data["IsHTTPS"],
            data["NoOfQMarkInURL"],
            data["NoOfAmpersandInURL"],
            data["NoOfOtherSpecialCharsInURL"],
            data["SpacialCharRatioInURL"]
        ]

        features_array = np.array(features).reshape(1, -1)

        prediction = model.predict(features_array)[0]
        proba = model.predict_proba(features_array)[0]

        result = "Legitimate" if prediction == 1 else "Phishing"

        return jsonify({
            "success": True,
            "data": {
                "prediction": result,
                "raw_prediction": int(prediction),
                "probabilities": {
                    "phishing": float(proba[0]),
                    "legitimate": float(proba[1])
                }
            },
            "message": "Prediction successful"
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)