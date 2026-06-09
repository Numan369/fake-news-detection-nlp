import torch
import re
import string

from transformers import AutoTokenizer, AutoModelForSequenceClassification


 
# 1. Load Saved Modern Model
 

model_path = "models/distilbert_fake_news_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()


 
# 2. Text Cleaning Function
 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


 
# 3. Prediction Function
 

def predict_news_modern(news_text):
    cleaned_text = clean_text(news_text)

    encoding = tokenizer(
        cleaned_text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    if "token_type_ids" in encoding:
        del encoding["token_type_ids"]

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()

    confidence = probabilities[0][prediction].item() * 100

    if prediction == 0:
        result = "Fake News"
    else:
        result = "Real News"

    return result, confidence


 
# 4. Test Input
 

news_text = """
The government announced a new education policy today.
According to official sources, the policy will be implemented next year.
"""


 
# 5. Show Result
 

result, confidence = predict_news_modern(news_text)

print("\n===== Modern Model Prediction Result =====")
print("Input News:")
print(news_text)
print("Prediction:", result)
print(f"Confidence: {confidence:.2f}%")
print("Model Used: DistilBERT")