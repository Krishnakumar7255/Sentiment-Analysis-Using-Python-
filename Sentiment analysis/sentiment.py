from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "I love this product",
    "This is amazing",
    "I hate this",
    "This is bad",
    "Very happy with service",
    "Worst experience ever"
]

labels = [1,1,0,0,1,0]

cv = CountVectorizer()
X = cv.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

test = ["I love the service"]
test_vec = cv.transform(test)

print(model.predict(test_vec))