import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature1', 'Feature2']]

db = DBSCAN(eps=0.5, min_samples=5)

data['Cluster'] = db.fit_predict(X)

plt.scatter(data['Feature1'], data['Feature2'], c=data['Cluster'])

plt.title("DBSCAN Clustering")
plt.show()