from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import traceback

app = Flask(__name__)

# ============ Load trained model ============
try:
    model = joblib.load("model/pipeline.joblib")
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# ============ Home Page ============
@app.route('/')
def home():
    return render_template('index.html')

# ============ Prediction Route ============
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        df = pd.DataFrame([data])

        # Normalize column names
        df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

        # 🔹 Convert text values (same as in training)
        mapping = {
            'yes': 1, 'no': 0,
            'male': 1, 'female': 0,
            'm': 1, 'f': 0,
            'true': 1, 'false': 0,
            'positive': 1, 'negative': 0
        }
        df = df.applymap(lambda v: mapping.get(str(v).strip().lower(), v) if pd.notna(v) else v)

        # Align with model columns if available
        if hasattr(model, "feature_names_in_"):
            expected_cols = model.feature_names_in_
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = None
            df = df[expected_cols]

        # Predict
        pred = model.predict(df)[0]
        risk = "High Risk of Diabetes" if int(pred) == 1 else "Low Risk of Diabetes"

        return jsonify({"prediction": risk})

    except Exception as e:
        print("❌ Error during prediction:", e)
        print(traceback.format_exc())
        return jsonify({"prediction": "Error during prediction"})

# ============ Run App ============
if __name__ == '__main__':
    print("🚀 Starting Flask server...")
    app.run(debug=True)
