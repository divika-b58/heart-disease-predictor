"""
Heart Disease Risk Predictor — Flask Web App
Run: python app.py  →  http://127.0.0.1:5000
"""

import pickle
import numpy as np
from flask import Flask, request, render_template, jsonify

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    data = pickle.load(f)
pipeline = data["pipeline"]
features  = data["features"]

FEATURE_META = {
    "age":      ("Age",                          "years",                            29, 77),
    "sex":      ("Sex",                          "0 = Female, 1 = Male",             0, 1),
    "cp":       ("Chest Pain Type",              "0=Typical  1=Atypical  2=Non-anginal  3=Asymptomatic", 0, 3),
    "trestbps": ("Resting Blood Pressure",       "mm Hg",                            94, 200),
    "chol":     ("Serum Cholesterol",            "mg/dl",                            126, 564),
    "fbs":      ("Fasting Blood Sugar > 120",    "0 = No, 1 = Yes",                 0, 1),
    "restecg":  ("Resting ECG",                  "0=Normal  1=ST-T Wave  2=LV Hypertrophy", 0, 2),
    "thalach":  ("Max Heart Rate Achieved",      "bpm",                              71, 202),
    "exang":    ("Exercise Induced Angina",      "0 = No, 1 = Yes",                 0, 1),
    "oldpeak":  ("ST Depression (exercise)",     "0.0 – 6.2",                       0.0, 6.2),
    "slope":    ("Slope of Peak ST Segment",     "0=Upsloping  1=Flat  2=Downsloping", 0, 2),
    "ca":       ("Major Vessels (fluoroscopy)",  "0 – 3",                            0, 3),
    "thal":     ("Thalassemia",                  "1=Normal  2=Fixed Defect  3=Reversible", 1, 3),
}

@app.route("/")
def index():
    return render_template("index.html", meta=FEATURE_META, features=features)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        vals = [float(request.form.get(f, 0)) for f in features]
        arr  = np.array(vals).reshape(1, -1)
        pred = int(pipeline.predict(arr)[0])
        prob = round(float(pipeline.predict_proba(arr)[0][1]) * 100, 1)
        return jsonify({
            "prediction": pred,
            "label":      "High Risk ⚠️" if pred == 1 else "Low Risk ✅",
            "probability": prob,
            "color":       "#c62828" if pred == 1 else "#2e7d32",
            "message":     ("This patient shows signs of heart disease. Please consult a cardiologist."
                            if pred == 1 else
                            "No strong indicators of heart disease detected.")
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
