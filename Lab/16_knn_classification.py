import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature1', 'Feature2']]
y = data['Target']

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X, y)

print("KNN Model Trained")