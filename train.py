import pandas as pd, pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text

df = pd.read_csv('data/dataset.csv')
df['text'] = df['text'].apply(clean_text)

X = df['text']
y = df['label']

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2)

models = {
    "logistic": LogisticRegression(),
    "svm": SVC(probability=True),
    "nb": MultinomialNB()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pickle.dump(model, open(f"models/{name}.pkl", "wb"))

pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))
print("Training Done")