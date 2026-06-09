# Fake News Detection using Traditional and Modern NLP Approaches

## Project Overview

This project is a Fake News Detection system developed as a Natural Language Processing course project. The system classifies news articles as Fake or Real using both a traditional machine learning approach and a modern Transformer-based NLP approach.

The main goal of this project is to compare two different NLP approaches on the same task using the same cleaned dataset and evaluation metrics.

## Models Used

### Traditional Baseline Model

TF-IDF Vectorization + Logistic Regression

### Modern NLP Model

DistilBERT for Sequence Classification

## Dataset

Dataset name: WELFake Dataset

Original dataset size: 72,134 news articles  
Real news articles: 35,028  
Fake news articles: 37,106  

The original WELFake dataset contains news title, news text, and label columns. In this project, a cleaned and balanced subset of around 30,000 news articles was created for final training and evaluation.

Labels used in this project:

0 = Fake News  
1 = Real News

Both models were trained and evaluated on the same cleaned dataset to make the comparison fair.

Dataset source:

Kaggle WELFake Dataset: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

Zenodo WELFake Dataset: https://zenodo.org/records/4561253

## Results

| Model | Dataset | Accuracy |
|---|---|---|
| TF-IDF + Logistic Regression | Cleaned WELFake 30k subset | 93.25% |
| DistilBERT | Cleaned WELFake 30k subset | 98.02% |

DistilBERT improved the accuracy by 4.77 percentage points compared to the traditional baseline model.

## Important Note

The trained DistilBERT model folder is not included in this repository due to GitHub file size limits.

The cleaned 30k dataset file is also not included in this repository because of its large file size. It can be recreated from the original WELFake dataset using the script:

```bash
python src/create_clean_30k_dataset.py
```

To use the DistilBERT option in the Streamlit app, train the model using:

```bash
python src/train_modern_model.py
```

Or place the trained DistilBERT model folder manually at:

```text
models/distilbert_fake_news_model/
```

The traditional TF-IDF + Logistic Regression model files are included because they are lightweight.

This system is a fake news classification project based on learned text patterns. It is not a live fact-checking system.

## Features

- Text-based fake news prediction
- URL-based article extraction
- Model selection between traditional and modern NLP models
- Prediction confidence score
- Streamlit web interface
- Traditional vs modern model comparison

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Streamlit
- Trafilatura
- Google Colab

## Project Structure

```text
Fake News Detection/
│
├── app.py
├── README.md
├── requirements.txt
├── results_summary.txt
│
├── dataset/
│   └── WELFake_30k_clean.csv        # not uploaded to GitHub due to file size
│
├── models/
│   ├── traditional_30k_fake_news_model.pkl
│   └── tfidf_30k_vectorizer.pkl
│
├── src/
│   ├── create_clean_30k_dataset.py
│   ├── train_traditional_30k_model.py
│   ├── train_modern_model.py
│   ├── test_traditional_model.py
│   └── test_modern_model.py
│
└── screenshots/
```

## How to Run

Create and activate a virtual environment:

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```bash
venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

If Streamlit is not recognized, use:

```bash
python -m streamlit run app.py
```

## Screenshots

### Streamlit App

![Streamlit App](screenshots/app_home.png)

### Prediction Output

![Prediction Output](screenshots/prediction_output.png)

### Model Results

![Model Results](screenshots/results.png)

## Methodology

1. Loaded the WELFake dataset.
2. Combined title and text into one content column.
3. Cleaned the text by removing URLs, HTML tags, punctuation, numbers, and extra spaces.
4. Created a balanced cleaned 30k subset.
5. Trained TF-IDF + Logistic Regression as the traditional baseline.
6. Fine-tuned DistilBERT as the modern NLP model.
7. Evaluated both models using accuracy, precision, recall, F1-score, and confusion matrix.
8. Built a Streamlit app for text and URL-based prediction.

## Limitations

- The system classifies news based on learned text patterns.
- It does not perform live fact-checking.
- URL extraction may fail for some websites.
- The DistilBERT model requires more computing resources.
- The current system mainly supports English news text.
- Large dataset and Transformer model files are not included in the GitHub repository due to file size limitations.

## Future Work

- Add real-time fact-checking using trusted evidence sources.
- Add claim extraction and evidence retrieval.
- Add source credibility checking.
- Deploy the app online.
- Add multilingual fake news detection.
- Build a browser extension.

## Conclusion

This project shows that both traditional and modern NLP methods can be used for fake news detection. The traditional TF-IDF + Logistic Regression model performed well with 93.25% accuracy, while the modern DistilBERT model achieved better performance with 98.02% accuracy due to its contextual understanding.
