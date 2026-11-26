import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the trained model once, when the server starts
saved = joblib.load("iris_model.joblib")
model, names = saved["model"], saved["names"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = [float(data[k]) for k in
                  ("sepal_length", "sepal_width", "petal_length", "petal_width")]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Send 4 numbers: sepal_length, sepal_width, petal_length, petal_width"}), 400

    probabilities = model.predict_proba([values])[0]
    best = int(probabilities.argmax())
    return jsonify({
        "prediction": str(names[best]),
        "confidence": round(float(probabilities[best]), 3),
        "all": {str(n): round(float(p), 3) for n, p in zip(names, probabilities)},
    })

if __name__ == "__main__":
    app.run(debug=True)