import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature1', 'Feature2']]

model = KMeans(n_clusters=3)

data['Cluster'] = model.fit_predict(X)

plt.scatter(data['Feature1'], data['Feature2'], c=data['Cluster'])
plt.title("K-Means Clustering")
plt.show()