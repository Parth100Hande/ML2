import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['StudyHours']]
y = data['Marks']

model = LinearRegression()
model.fit(X, y)

pred = model.predict(X)

plt.scatter(X, y)
plt.plot(X, pred)
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.show()