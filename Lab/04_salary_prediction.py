import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Experience']]
y = data['Salary']

model = LinearRegression()
model.fit(X, y)

pred = model.predict(X)

plt.scatter(X, y)
plt.plot(X, pred)
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.show()