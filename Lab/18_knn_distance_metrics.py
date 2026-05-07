import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("dataset.csv")

print(data.head())

X = data.drop('Target', axis=1)
y = data['Target']

euclidean = KNeighborsClassifier(metric='euclidean')
manhattan = KNeighborsClassifier(metric='manhattan')

euclidean.fit(X, y)
manhattan.fit(X, y)

print("Euclidean metric completed")
print("Manhattan metric completed")