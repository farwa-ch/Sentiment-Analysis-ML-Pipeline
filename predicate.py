import pickle
from preprocess import clean_text

model = pickle.load(open("models/svm.pkl","rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl","rb"))

def predict(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec).max()
    return pred,prob