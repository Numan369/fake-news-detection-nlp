import pandas as pd
import re
import string
import torch

from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


 
# 1. Basic Setup
 

dataset_path = "dataset/WELFake_Dataset.csv"
model_name = "distilbert-base-uncased"

print("===== Modern Model Data Preparation =====")
print("Using device:", "cuda" if torch.cuda.is_available() else "cpu")


 
# 2. Load Dataset
 

df = pd.read_csv(dataset_path)

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

df["content"] = df["title"] + " " + df["text"]
df = df[["content", "label"]]
df = df[df["content"].str.strip() != ""]

print("\nOriginal dataset shape:", df.shape)
print("Original label distribution:")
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


print("\nCleaning text...")
df["content"] = df["content"].apply(clean_text)


 
# 4. Create Small Balanced Sample
 

fake_df = df[df["label"] == 0].sample(n=1000, random_state=42)
real_df = df[df["label"] == 1].sample(n=1000, random_state=42)

sample_df = pd.concat([fake_df, real_df], axis=0)
sample_df = sample_df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nSample dataset shape:", sample_df.shape)
print("Sample label distribution:")
print(sample_df["label"].value_counts())


 
# 5. Train/Test Split
 

X_train, X_test, y_train, y_test = train_test_split(
    sample_df["content"],
    sample_df["label"],
    test_size=0.2,
    random_state=42,
    stratify=sample_df["label"]
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


 
# 6. Load DistilBERT Tokenizer
 

print("\nLoading DistilBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

 
# 7. Create Custom Dataset Class
 

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        label = self.labels[index]

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        if "token_type_ids" in encoding:
            del encoding["token_type_ids"]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }
    
 
# 8. Create DataLoaders
 

train_dataset = FakeNewsDataset(X_train, y_train, tokenizer)
test_dataset = FakeNewsDataset(X_test, y_test, tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

print("\nTrain batches:", len(train_loader))
print("Test batches:", len(test_loader))


 
# 9. Load DistilBERT Classification Model
 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)

print("\nDistilBERT model loaded successfully!")
print("Training device:", device)



 
# 10. Train DistilBERT Model
 

epochs = 1

print("\n===== Starting DistilBERT Training =====")

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")

    model.train()
    total_loss = 0

    for batch_index, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

        if (batch_index + 1) % 20 == 0:
            print(f"Batch {batch_index + 1}/{len(train_loader)} - Loss: {loss.item():.4f}")

    average_loss = total_loss / len(train_loader)
    print(f"Average Training Loss: {average_loss:.4f}")

  
# 11. Evaluate DistilBERT Model
 

print("\n===== Evaluating DistilBERT Model =====")

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = accuracy_score(all_labels, all_predictions)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(all_labels, all_predictions, target_names=["Fake", "Real"]))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_predictions)) 

#save the model

modern_model_path = "models/distilbert_fake_news_model"

model.save_pretrained(modern_model_path)
tokenizer.save_pretrained(modern_model_path)

print("\n===== Saving Modern Model =====")
print(f"DistilBERT model saved at: {modern_model_path}")
print("Modern model pipeline completed successfully!")

print("\nModern data preparation completed successfully!")