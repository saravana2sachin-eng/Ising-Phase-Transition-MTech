import os
import joblib
from flask import Flask, request, jsonify

# Create Flask app
app = Flask(__name__)

# Get base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build model path correctly
model_path = os.path.join(BASE_DIR, "models", "ising_model.pkl")

# Load trained ML model
model = joblib.load(model_path)


@app.route("/")
def home():
    return "Ising Phase Classification API Running"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    temperature = float(data["temperature"])
    magnetization = float(data["magnetization"])

    prediction = model.predict([[temperature, magnetization]])

    phase = "Ordered" if prediction[0] == 1 else "Disordered"

    return jsonify({
        "temperature": temperature,
        "magnetization": magnetization,
        "predicted_phase": phase
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9000, debug=False)
