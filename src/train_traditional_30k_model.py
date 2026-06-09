import pandas as pd
import re
import string
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


 
# 1. Load Clean 30k Dataset
 

dataset_path = "dataset/WELFake_30k_clean.csv"

df = pd.read_csv(dataset_path)

print("\n===== 1. Clean 30k Dataset Loaded =====")
print("Dataset shape:", df.shape)
print("Columns:", list(df.columns))
print("Label distribution:")
print(df["label"].value_counts())


 
# 2. Handle Missing Values
 

df["content"] = df["content"].fillna("")

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

df = df[df["content"].str.strip() != ""]

print("\n===== 2. After Basic Cleaning =====")
print("Dataset shape:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())


 
# 3. Text Cleaning Function
 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("\n===== 3. Cleaning Text =====")
df["content"] = df["content"].apply(clean_text)

print("Sample cleaned text:")
print(df["content"].iloc[0][:500])


 
# 4. Train/Test Split
 

X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== 4. Train/Test Split =====")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())


 
# 5. TF-IDF Vectorization
 

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\n===== 5. TF-IDF Vectorization =====")
print("X_train_tfidf shape:", X_train_tfidf.shape)
print("X_test_tfidf shape:", X_test_tfidf.shape)


 
# 6. Train Logistic Regression
 

model = LogisticRegression(max_iter=1000)

print("\n===== 6. Training Logistic Regression Model on 30k Dataset =====")
model.fit(X_train_tfidf, y_train)
print("Model training completed successfully!")


 
# 7. Evaluate Model
 

print("\n===== 7. Evaluating 30k Traditional Model =====")

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


 
# 8. Save 30k Comparison Model
 

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/traditional_30k_fake_news_model.pkl")
joblib.dump(tfidf, "models/tfidf_30k_vectorizer.pkl")

print("\n===== 8. Saving 30k Traditional Model =====")
print("Model saved at: models/traditional_30k_fake_news_model.pkl")
print("TF-IDF vectorizer saved at: models/tfidf_30k_vectorizer.pkl")

print("\nTraditional 30k model pipeline completed successfully!")