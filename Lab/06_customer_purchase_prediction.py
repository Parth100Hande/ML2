import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Age', 'Income']]
y = data['Purchased']

model = LogisticRegression()
model.fit(X, y)

sns.scatterplot(x='Age', y='Income', hue='Purchased', data=data)
plt.title("Customer Purchase Prediction")
plt.show()