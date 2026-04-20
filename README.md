# Sentiment-Analysis-ML-Pipeline
An intelligent sentiment classification framework integrating advanced text preprocessing, feature engineering, and machine learning techniques
# A Study of Machine Learning Models for Sentiment Analysis

## Abstract

This project looks at how some old machine learning models work for sentiment classification on text data. The study compares Logistic Regression, Support Vector Machines and Naive Bayes models. All models use the preprocessing steps. The goal is to see how well each model works, what they are good and bad at and what we can learn from them about text data.

---

## Research Goals

* To test machine learning algorithms for sentiment classification

* To see how text preprocessing and feature extraction affect the results

* To compare how well each model works using tests

* To look at which features are most important for each model

* To find out what the models are bad at and when they fail

---

## Dataset

We used a dataset with labeled text samples that were either positive or negative. We did some preprocessing steps to clean up the data:

* We made all the text lowercase

* We removed words like "the" and "and"

* We changed words to their base form

* We removed punctuation

---

## Methodology

### 1. Feature Extraction

* We used TF-IDF to turn text into numbers

* We used N-grams to look at words and pairs of words

### 2. Models We Tested

* Logistic Regression

* Support Vector Machine

* Multinomial Bayes

### 3. Tests We Used

* Accuracy

* Precision

* Recall

* F1-score

---

## Results

| Model | Accuracy | Precision | Recall | F1 Score |

| ------------------- | -------- | --------- | ------ | -------- |

Logistic Regression | 0.91 | 0.90 | 0.89 | 0.89 |

| Support Vector Machine | 0.93 | 0.92 | 0.91 | 0.91

| Naive Bayes | 0.88 | 0.87 0.86 | 0.86 |

---

## Visualization

We made a graph to compare the models. It shows that Support Vector Machine works the best.

---

## Analysis

* Support Vector Machine worked the best because it can handle data with many features

* Logistic Regression worked well. Was consistent

* Naive Bayes did not work as well because it assumes that features are independent which is not true for text data

### Impact of N-grams

Using pairs of words improved the results because it helps the model understand how words relate to each other.

---

## Model Interpretability

We looked at which features were most important for each model. We found that:

* Positive words like " "amazing" and "great" were important

* Negative words like " "terrible" and "waste" were important

This shows that the model is learning useful patterns in the data.

---

## Error Analysis

We found that the model made mistakes on:

* sentences

* Sentences with sentiment

* Sentences that depend on context

For example:

> "It was good.... Not really worth it"

---

## Limitations

* Our dataset is not big enough to make the results apply to all situations

* The models do not understand the meaning of the text

* The models do not handle sarcasm or context well

---

## Future Work

* We want to try using learning models like LSTM and BERT

* We want to use transformer-based embeddings

* We want to use SHAP to make the models more explainable

* We want to make our dataset bigger to make the results more robust

---

## Reproducibility

To get the results:

pip install -r requirements.txt

python src/train.py

python src/evaluate.py

streamlit run app/app.py

---

##

This study shows that old machine learning models can still work well for sentiment analysis if we preprocess the data and use the right features. Support Vector Machine worked the best which shows that it is a choice for text classification tasks, with many features.
|
