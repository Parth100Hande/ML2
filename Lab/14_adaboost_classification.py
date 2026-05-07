import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("dataset.csv")

print(data.head())

X = data.drop('Target', axis=1)
y = data['Target']

model = AdaBoostClassifier(n_estimators=50)

model.fit(X, y)

pred = model.predict(X)

print("Accuracy:", accuracy_score(y, pred))