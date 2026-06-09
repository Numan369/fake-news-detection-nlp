import pandas as pd
import re
import string
import os


dataset_path = "dataset/WELFake_Dataset.csv"

df = pd.read_csv(dataset_path)

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

df["content"] = df["title"] + " " + df["text"]
df = df[["content", "label"]]
df = df[df["content"].str.strip() != ""]

print("Original dataset shape:", df.shape)
print("Original label distribution:")
print(df["label"].value_counts())


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("\nCleaning text...")
df["content"] = df["content"].apply(clean_text)


fake_df = df[df["label"] == 0].sample(n=15000, random_state=42)
real_df = df[df["label"] == 1].sample(n=15000, random_state=42)

clean_df = pd.concat([fake_df, real_df], axis=0)
clean_df = clean_df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nClean 30k dataset shape:", clean_df.shape)
print("Clean 30k label distribution:")
print(clean_df["label"].value_counts())

output_path = "dataset/WELFake_30k_clean.csv"
clean_df.to_csv(output_path, index=False)

print("\nSaved clean dataset at:", output_path)