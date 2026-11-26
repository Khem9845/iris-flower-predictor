from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

iris = load_iris()
X, y = iris.data, iris.target

models = {
    "Decision Tree (unlimited)": DecisionTreeClassifier(random_state=42),
    "Decision Tree (max depth 3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=200),
}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{name:30} mean: {scores.mean():.3f}   folds: {scores.round(2)}")