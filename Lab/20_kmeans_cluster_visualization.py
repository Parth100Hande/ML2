import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = pd.read_csv("dataset.csv")

print(data.head())

X = data[['Feature1', 'Feature2']]

kmeans = KMeans(n_clusters=3)

data['Cluster'] = kmeans.fit_predict(X)

sns.scatterplot(
    x='Feature1',
    y='Feature2',
    hue='Cluster',
    data=data
)

plt.title("Cluster Visualization")
plt.show()