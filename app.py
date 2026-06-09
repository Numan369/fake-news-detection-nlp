import streamlit as st
import joblib
import re
import string
import trafilatura
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification


 
# 1. Page Configuration
 

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)


 
# 2. Load Traditional 30k Model
 

@st.cache_resource
def load_traditional_model():
    model = joblib.load("models/traditional_30k_fake_news_model.pkl")
    vectorizer = joblib.load("models/tfidf_30k_vectorizer.pkl")
    return model, vectorizer


 
# 3. Load Modern DistilBERT Model
 

@st.cache_resource
def load_modern_model():
    model_path = "models/distilbert_fake_news_model"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    model.to(device)
    model.eval()

    return tokenizer, model, device


traditional_model, tfidf = load_traditional_model()
modern_tokenizer, modern_model, device = load_modern_model()


 
# 4. Text Cleaning Function
 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


 
# 5. Traditional TF-IDF Prediction
 

def predict_traditional(news_text):
    cleaned_text = clean_text(news_text)
    vectorized_text = tfidf.transform([cleaned_text])

    prediction = traditional_model.predict(vectorized_text)[0]
    probability = traditional_model.predict_proba(vectorized_text)[0]

    confidence = max(probability) * 100

    if prediction == 0:
        result = "Fake News"
    else:
        result = "Real News"

    return result, confidence


 
# 6. Modern DistilBERT Prediction
 

def predict_modern(news_text):
    cleaned_text = clean_text(news_text)

    encoding = modern_tokenizer(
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
        outputs = modern_model(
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


 
# 7. Main Prediction Function


def predict_news(news_text, selected_model):
    if selected_model == "Traditional TF-IDF + Logistic Regression":
        result, confidence = predict_traditional(news_text)
        model_used = "Traditional TF-IDF + Logistic Regression"

    else:
        result, confidence = predict_modern(news_text)
        model_used = "Modern DistilBERT"

    return result, confidence, model_used


 
# 8. URL Article Extraction Function
 

def extract_article_from_url(url):
    downloaded = trafilatura.fetch_url(url)

    if downloaded is None:
        return None

    article_text = trafilatura.extract(downloaded)

    return article_text


 
# 9. Display Prediction Result
 

def show_prediction_result(result, confidence, model_used):
    if result == "Fake News":
        st.error(f"Prediction: {result}")
    else:
        st.success(f"Prediction: {result}")

    st.write(f"Confidence: **{confidence:.2f}%**")
    st.write(f"Model Used: **{model_used}**")


 
# 10. Streamlit App Interface
 

st.title("📰 Fake News Detection System")

st.write(
    "This web app classifies news articles as **Fake** or **Real** "
    "using a traditional NLP baseline and a modern Transformer-based model."
)

st.info(
    "Note: This system predicts based on learned text patterns. "
    "It does not perform live fact-checking from external sources."
)

st.markdown(
    """
    **Model Comparison Used in Project**
    
    - Traditional TF-IDF + Logistic Regression: **93.25% accuracy**
    - Modern DistilBERT: **98.02% accuracy**
    - Dataset: Cleaned balanced WELFake subset of approximately **30,000 articles**
    """
)

selected_model = st.radio(
    "Choose Model:",
    [
        "Traditional TF-IDF + Logistic Regression",
        "Modern DistilBERT"
    ]
)

tab1, tab2 = st.tabs(["Check by Text", "Check by URL"])


 
# 11. Tab 1: Check by Text
 

with tab1:
    st.subheader("Check News by Text")

    user_text = st.text_area(
        "Paste news headline or article text here:",
        height=220
    )

    if st.button("Check Text"):
        if user_text.strip() == "":
            st.warning("Please enter some news text first.")
        else:
            with st.spinner("Analyzing news text..."):
                result, confidence, model_used = predict_news(
                    user_text,
                    selected_model
                )

            show_prediction_result(result, confidence, model_used)


 
# 12. Tab 2: Check by URL
 

with tab2:
    st.subheader("Check News by URL")

    user_url = st.text_input(
        "Paste news article URL here:"
    )

    if st.button("Check URL"):
        if user_url.strip() == "":
            st.warning("Please enter a news article URL first.")
        else:
            with st.spinner("Extracting article text from URL..."):
                article_text = extract_article_from_url(user_url)

            if article_text is None or article_text.strip() == "":
                st.error(
                    "Could not extract article text from this URL. "
                    "Please try another URL or use the text input option."
                )
            else:
                st.success("Article text extracted successfully.")

                with st.expander("View Extracted Article Text"):
                    st.write(article_text[:3000])

                with st.spinner("Analyzing extracted article..."):
                    result, confidence, model_used = predict_news(
                        article_text,
                        selected_model
                    )

                show_prediction_result(result, confidence, model_used)