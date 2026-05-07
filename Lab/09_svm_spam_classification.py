import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC

data = pd.read_csv("dataset.csv")

print(data.head())

X = data['EmailText']
y = data['Spam']

cv = CountVectorizer()

X = cv.fit_transform(X)

model = SVC()
model.fit(X, y)

print("Spam classifier trained successfully")