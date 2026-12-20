# Sentiment Analysis Using Deep Learning

## Project Overview
This project is a Sentiment Analysis application that uses Deep Learning and Natural Language Processing (NLP) techniques to classify text into three sentiment categories:

- Positive
- Negative
- Neutral

The project includes two deep learning models and an interactive web application built using Streamlit.

## Models Used

### 1. BiLSTM
- Bidirectional Long Short-Term Memory (BiLSTM).
- Text preprocessing and tokenization.
- Sequence padding for model input.

### 2. DistilBERT
- Transformer-based language model.
- Fine-tuned for sentiment classification.
- Uses the Hugging Face Transformers framework.

## Technologies & Libraries
- Python
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- NLTK
- Scikit-learn
- Streamlit
- NumPy

## Project Structure

```text
Sentiment-Analysis-project/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── bilstm_model.keras
│   ├── keras_tokenizer.pkl
│   ├── label_encoder.pkl
│   ├── sequence_config.json
│   │
│   └── distilbert_sentiment_model/
├── screenshots/
│   ├── home_page.png
│   ├── positive_prediction.png
│   └── negative_prediction.png
│
└── notebook/
    └── NLP.ipynb
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/ai6829071-lgtm/Sentiment-Analysis-project.git
```

2. Navigate to the project directory:

```bash
cd Sentiment-Analysis-project
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

**Note:** Git LFS is required to download the large model files correctly.

## Web Application

The project includes an interactive Streamlit interface for sentiment prediction.

## Repository
[GitHub – Sentiment Analysis Project](https://github.com/ai6829071-lgtm/Sentiment-Analysis-project)

---

Developed as a Python, Deep Learning, and NLP project.

## Application Screenshots

### Streamlit Application Interface

![Streamlit Interface](screenshots/home_page.png)

### Positive Sentiment Prediction

![Positive Prediction](screenshots/positive_prediction.png)

### Negative Sentiment Prediction

![Negative Prediction](screenshots/negative_prediction.png)
