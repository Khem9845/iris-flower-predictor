from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load the data
iris = load_iris()
X = iris.data      # measurements (inputs)
y = iris.target    # species (answers)

# 2. Split: 80% to learn from, 20% to test on
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create and train the model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# 4. Test it on flowers it has never seen
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# 5. Predict a brand-new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]
result = model.predict(new_flower)
print("Predicted species:", iris.target_names[result[0]])
from sklearn.tree import export_text

# Show the rules the model learned
print("\nRules the model learned:")
print(export_text(model, feature_names=iris.feature_names))

# Show which measurements mattered most
print("Feature importance:")
for name, score in zip(iris.feature_names, model.feature_importances_):
    print(f"  {name}: {score:.2f}")