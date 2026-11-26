import joblib

saved = joblib.load("iris_model.joblib")
model, names = saved["model"], saved["names"]

flower = [[6.7, 3.0, 5.2, 2.3]]
probabilities = model.predict_proba(flower)[0]
best = probabilities.argmax()
print(f"Loaded model predicts: {names[best]} ({probabilities[best]:.0%} confident)")