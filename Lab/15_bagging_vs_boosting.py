import pandas as pd
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("dataset.csv")

print(data.head())

X = data.drop('Target', axis=1)
y = data['Target']

bag = BaggingClassifier(estimator=DecisionTreeClassifier())
boost = AdaBoostClassifier()

bag.fit(X, y)
boost.fit(X, y)

print("Bagging Accuracy:", accuracy_score(y, bag.predict(X)))
print("Boosting Accuracy:", accuracy_score(y, boost.predict(X)))