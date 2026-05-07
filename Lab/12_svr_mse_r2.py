import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature']]
y = data['Target']

model = SVR()
model.fit(X, y)

pred = model.predict(X)

print("MSE:", mean_squared_error(y, pred))
print("R2 Score:", r2_score(y, pred))