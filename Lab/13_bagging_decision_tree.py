import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("dataset.csv")

print(data.head())

X = data.drop('Target', axis=1)
y = data['Target']

model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=10
)

model.fit(X, y)

pred = model.predict(X)

print("Accuracy:", accuracy_score(y, pred))