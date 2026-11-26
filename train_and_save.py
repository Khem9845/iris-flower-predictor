import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=200)
model.fit(iris.data, iris.target)

joblib.dump({"model": model, "names": iris.target_names}, "iris_model.joblib")
print("Model trained and saved to iris_model.joblib")