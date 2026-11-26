from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Train on all 150 flowers (we already validated this model in Step 4)
iris = load_iris()
model = LogisticRegression(max_iter=200)
model.fit(iris.data, iris.target)

print("Iris Flower Predictor (type 'q' to quit)\n")

while True:
    entry = input("Enter sepal length, sepal width, petal length, petal width (cm), separated by commas:\n> ")
    if entry.strip().lower() == "q":
        print("Goodbye!")
        break

    try:
        values = [float(v) for v in entry.split(",")]
        if len(values) != 4:
            print("Please enter exactly 4 numbers.\n")
            continue
    except ValueError:
        print("Numbers only, please. Example: 5.1, 3.5, 1.4, 0.2\n")
        continue

    probabilities = model.predict_proba([values])[0]
    best = probabilities.argmax()

    print(f"\nPrediction: {iris.target_names[best]}  ({probabilities[best]:.0%} confident)")
    for name, p in zip(iris.target_names, probabilities):
        print(f"  {name:12} {p:.0%}")
    print()