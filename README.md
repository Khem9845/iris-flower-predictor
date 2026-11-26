# Iris Flower Predictor - My First AI Web App
A machine learning web app that predicts iris flower species from four measurements, with confidence scores for each prediction.
## Features
- Trains and compares 4 ML algorithms using 5-fold cross-validation
- Demonstrates overfitting (unlimited vs. depth-limited decision tree)
- Saves the trained model to disk and reuses it without retraining
- Flask REST API that serves predictions as JSON
- HTML/JavaScript frontend with probability bars and a low-confidence warning
## Tech Stack
Python, scikit-learn, Flask, joblib, HTML, CSS, JavaScript
## Model Comparison (5-fold cross-validation)
| Model | Mean Accuracy |
|---|---|
| Decision Tree (unlimited) | 0.953 |
| Decision Tree (max depth 3) | 0.973 |
| K-Nearest Neighbors | 0.973 |
| Logistic Regression | 0.973 |
## How to Run
d
Set-Content README.md @'
# Iris Flower Predictor - My First AI Web App
A machine learning web app that predicts iris flower species from four measurements, with confidence scores for each prediction.
## Features
- Trains and compares 4 ML algorithms using 5-fold cross-validation
- Demonstrates overfitting (unlimited vs. depth-limited decision tree)
- Saves the trained model to disk and reuses it without retraining
- Flask REST API that serves predictions as JSON
- HTML/JavaScript frontend with probability bars and a low-confidence warning
## Tech Stack
Python, scikit-learn, Flask, joblib, HTML, CSS, JavaScript
## Model Comparison (5-fold cross-validation)
| Model | Mean Accuracy |
|---|---|
| Decision Tree (unlimited) | 0.953 |
| Decision Tree (max depth 3) | 0.973 |
| K-Nearest Neighbors | 0.973 |
| Logistic Regression | 0.973 |
## How to Run
    pip install -r requirements.txt
    python train_and_save.py
    python app.py
Then open http://127.0.0.1:5000 in your browser.
## Project Files
- `first_model.py` - first decision tree model and its learned rules
- `compare_models.py` - cross-validation comparison of algorithms
- `predict_flower.py` - command-line predictor
- `train_and_save.py` / `use_model.py` - save and load the trained model
- `app.py` + `templates/index.html` - Flask web app
## Author
Khem Raj Khatiwada - [GitHub](https://github.com/Khem9845)
