import re
import string
import joblib


 
# 1. Load Saved Model and Vectorizer
 

model = joblib.load("models/traditional_fake_news_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


 
# 2. Text Cleaning Function
 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


 
# 3. Sample News Text
 

news_text = """
The government announced a new education policy today. 
According to official sources, the policy will be implemented next year.
"""


 
# 4. Clean and Convert Text
 

cleaned_text = clean_text(news_text)

vectorized_text = tfidf.transform([cleaned_text])


 
# 5. Make Prediction
 

prediction = model.predict(vectorized_text)[0]
probability = model.predict_proba(vectorized_text)[0]

confidence = max(probability) * 100


 
# 6. Show Result
 

if prediction == 0:
    result = "Fake News"
else:
    result = "Real News"

print("\n===== Prediction Result =====")
print("Input News:")
print(news_text)

print("Prediction:", result)
print(f"Confidence: {confidence:.2f}%")