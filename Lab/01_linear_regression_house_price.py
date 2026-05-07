import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset.csv")

print(data.head())

# Features and target
X = data[['Area']]
y = data['Price']

# Model training
model = LinearRegression()
model.fit(X, y)

# Prediction
pred = model.predict(X)

# Visualization
plt.scatter(X, y)
plt.plot(X, pred)
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs House Price")
plt.show()