import pandas as pd
import numpy as np
import re
import emoji

from cleantext import clean

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

path = "edos_labelled_data.csv"
df = pd.read_csv(path)
display(df.head())
df.columns

# Step 1: clean and transform
def preprocess_text(text):
  text = text.lower()
  text = re.sub(r'https?://\S+|www\.\S+', '', text) # remove urls: http, https, and www
  text = emoji.replace_emoji(text, replace='') # now remove emoji
  text = clean(
        text,
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        no_numbers=True,
        no_currency_symbols=True,
    )
  tokens = word_tokenize(text)
  tokens = [
        word for word in tokens
  ]
  return " ".join(tokens)

df['clean_text'] = df['text'].apply(preprocess_text)
df[['text', 'clean_text']].head()


# Step 2: balance this data
df['label'].value_counts() # check the label balance first

from sklearn.model_selection import train_test_split
from textattack.augmentation import WordNetAugmenter
augmenter = WordNetAugmenter()

X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=1086,
    random_state=42,
    stratify=df['label'] # this ensures that training and testing sets have the same proportion of class labels
)

train_df = pd.DataFrame({'clean_text': X_train, 'label': y_train})

# because there are ~3700 not sexist text and ~1500 sexist text, the imbalance needs to be fixed
major_df = train_df[train_df['label'] == 'not sexist']
minor_df = train_df[train_df['label'] == 'sexist']

diff = len(major_df) - len(minor_df)
print(f"Adding {diff} augmented samples to 'sexist' class...")

augmented_texts = []
minor_texts = minor_df['clean_text'].tolist()

for i in range(diff):
    text_to_augment = minor_texts[i % len(minor_texts)]
    augmented = augmenter.augment(text_to_augment)

    if len(augmented) > 0:
        augmented_texts.append(augmented[0])
    else:
        augmented_texts.append(text_to_augment) # if augment doesnt work then duplicate original

augmented_df = pd.DataFrame({
    'clean_text': augmented_texts,
    'label': ['sexist'] * len(augmented_texts)
})

train_df_balanced = pd.concat([train_df, augmented_df]).sample(frac=1, random_state=42)

X_train_balanced = train_df_balanced['clean_text']
y_train_balanced = train_df_balanced['label']

print(f"New Class Counts:\n{y_train_balanced.value_counts()}")

# Step 3: convert the cleaned and balanced texts into numerical representations!
# For this section, I'm using BERT and TF-IDF, BERT is excellent for understanding the context and nuance of human language, and TF-IDF is just easy to use and understand.

from transformers import BertTokenizer, BertModel
import torch

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

bert_model = BertModel.from_pretrained('bert-base-uncased')

def get_bert_embedding(text):

    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    embedding = outputs.last_hidden_state[:,0,:] # CLS token embedding, determining the category of a document, sentiment analysis
    return embedding.squeeze().numpy()


X_train_bert = np.array([
    get_bert_embedding(text)
    for text in X_train_balanced
])

X_test_bert = np.array([
    get_bert_embedding(text)
    for text in X_test
])

# Now do TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(
    max_features=2000,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train_balanced)
X_test_tfidf = tfidf.transform(X_test)

# Step 4: model selection
#The 3 models that I chose are Logistic Regression, SVM, and Random Forest.

# 1. Logistic Regression
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_bert, y_train_balanced)
pred_lr_bert = lr.predict(X_test_bert)

# 2. SVM
from sklearn.svm import LinearSVC

svm = LinearSVC()
svm.fit(X_train_bert, y_train_balanced)
pred_svm_bert = svm.predict(X_test_bert)

# 3. Random Forest
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_bert, y_train_balanced)
pred_rf_bert = rf.predict(X_test_bert)



# Now to do this again with TF-IDF

# 1. Logistic Regression
lr.fit(X_train_tfidf, y_train_balanced)
pred_lr_tfidf = lr.predict(X_test_tfidf)

# 2. SVM
svm.fit(X_train_tfidf, y_train_balanced)
pred_svm_tfidf = svm.predict(X_test_tfidf)

# 3. Random Forest
rf.fit(X_train_tfidf, y_train_balanced)
pred_rf_tfidf = rf.predict(X_test_tfidf)

# Step 5: Evaluation time!

from sklearn.metrics import classification_report

print("Logistic Regression - BERT")
print(classification_report(y_test, pred_lr_bert))
print("\nSVM - BERT")
print(classification_report(y_test, pred_svm_bert))
print("\nRandom Forest - BERT")
print(classification_report(y_test, pred_rf_bert))
print("-----------------------------------------")
print("Logistic Regression - TF-IDF")
print(classification_report(y_test, pred_lr_tfidf))
print("\nSVM - TF-IDF")
print(classification_report(y_test, pred_svm_tfidf))
print("\nRandom Forest - TF-IDF")
print(classification_report(y_test, pred_rf_tfidf))

results = []

models = [
    ('BERT + Logistic Regression', pred_lr_bert),
    ('BERT + SVM', pred_svm_bert),
    ('BERT + Random Forest', pred_rf_bert),
    ('TF-IDF + Logistic Regression', pred_lr_tfidf),
    ('TF-IDF + SVM', pred_svm_tfidf),
    ('TF-IDF + Random Forest', pred_rf_tfidf)
]

for model_name, predictions in models:

    report = classification_report(
        y_test,
        predictions,
        target_names=['not sexist', 'sexist'],
        output_dict=True
    )

    row = {
        'Feature + Model': model_name,

        'Sexist (P)': report['sexist']['precision'],
        'Sexist (R)': report['sexist']['recall'],
        'Sexist (F1)': report['sexist']['f1-score'],

        'Non-Sexist (P)': report['not sexist']['precision'],
        'Non-Sexist (R)': report['not sexist']['recall'],
        'Non-Sexist (F1)': report['not sexist']['f1-score'],

        'Weighted (P)': report['weighted avg']['precision'],
        'Weighted (R)': report['weighted avg']['recall'],
        'Weighted (F1)': report['weighted avg']['f1-score']
    }

    results.append(row)

results_df = pd.DataFrame(results)
results_df = results_df.round(2)

display(results_df)
