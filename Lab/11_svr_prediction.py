import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature']]
y = data['Target']

model = SVR(kernel='rbf')
model.fit(X, y)

pred = model.predict(X)

plt.scatter(X, y)
plt.plot(X, pred)
plt.title("SVR Prediction")
plt.show()