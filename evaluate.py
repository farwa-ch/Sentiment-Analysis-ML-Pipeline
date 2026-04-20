import pandas as pd, pickle, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocess import clean_text

df = pd.read_csv('data/dataset.csv')
df['text'] = df['text'].apply(clean_text)

X = df['text']
y = df['label']

vectorizer = pickle.load(open("models/vectorizer.pkl","rb"))
X_vec = vectorizer.transform(X)

models = ["logistic","svm","nb"]
results = []

for m in models:
    model = pickle.load(open(f"models/{m}.pkl","rb"))
    preds = model.predict(X_vec)

    acc = accuracy_score(y,preds)
    prec = precision_score(y,preds,pos_label="positive")
    rec = recall_score(y,preds,pos_label="positive")
    f1 = f1_score(y,preds,pos_label="positive")

    results.append([m,acc,prec,rec,f1])

df_res = pd.DataFrame(results,columns=["Model","Accuracy","Precision","Recall","F1"])
print(df_res)
df_res.to_csv("results.csv",index=False)

plt.figure()
plt.bar(df_res["Model"],df_res["Accuracy"])
plt.title("Model Comparison")
plt.savefig("accuracy.png")

# Explainability
model = pickle.load(open("models/logistic.pkl","rb"))
feature_names = vectorizer.get_feature_names_out()
coef = model.coef_[0]

top_pos = sorted(zip(coef,feature_names))[-5:]
top_neg = sorted(zip(coef,feature_names))[:5]

print("\nTop Positive Words:", top_pos)
print("\nTop Negative Words:", top_neg)