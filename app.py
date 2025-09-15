# app.py
# Flask API nhận input từ web, dự đoán xác suất vỡ nợ

from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import os

app = Flask(__name__, static_folder="static")

# ===============================
# 1. Load model và các file cần thiết
# ===============================
MODEL_DIR = "output_model"

model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
feature_names = pd.read_csv(os.path.join(MODEL_DIR, "feature_names.csv"))["feature"].tolist()

# ===============================
# 2. API chính để dự đoán
# ===============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        values = [float(data.get(feat, 0)) for feat in feature_names]

        X_input = pd.DataFrame([values], columns=feature_names)
        X_scaled = scaler.transform(X_input)

        prob = model.predict_proba(X_scaled)[0][1]
        pred = int(model.predict(X_scaled)[0])

        return jsonify({
            "prediction": pred,
            "probability": round(float(prob), 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ===============================
# 3. Giao diện web (index.html)
# ===============================
@app.route("/")
def serve_index():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(debug=True)
