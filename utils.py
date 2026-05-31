import pandas as pd
import numpy as np
import requests
import re
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text

def get_sentiment(text):
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"

def get_emotion(text):
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Simple rule-based emotion detection based on polarity and subjectivity
    if polarity > 0.5:
        return "Happy 😄"
    elif polarity < -0.5:
        return "Angry 😡"
    elif polarity > 0.1 and subjectivity > 0.5:
        return "Excited 🤩"
    elif polarity < -0.1 and subjectivity > 0.5:
        return "Disappointed 😞"
    else:
        return "Neutral 😐"

def scrape_and_preprocess_data():
    url = "https://dummyjson.com/products?limit=100"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None
        
    reviews_list = []
    review_id_counter = 1
    
    for product in data.get('products', []):
        product_name = product.get('title', 'Unknown Product')
        for review in product.get('reviews', []):
            reviews_list.append({
                'review_id': review_id_counter,
                'product_name': product_name,
                'review_text': review.get('comment', ''),
                'rating': review.get('rating', 3),
                'review_datetime': review.get('date', '')
            })
            review_id_counter += 1
            
    if not reviews_list:
        return None
        
    df = pd.DataFrame(reviews_list)
    
    # Preprocess text
    df['review_text'] = df['review_text'].fillna('')
    df['cleaned_text'] = df['review_text'].apply(clean_text)
    
    # Convert dates
    df['review_datetime'] = pd.to_datetime(df['review_datetime'], errors='coerce')
    df['date'] = df['review_datetime'].dt.date
    df['month'] = df['review_datetime'].dt.to_period('M').astype(str)
    df['hour'] = df['review_datetime'].dt.hour
    
    # Calculate sentiment based on text
    df['sentiment'] = df['cleaned_text'].apply(get_sentiment)
    df['predicted_emotion'] = df['cleaned_text'].apply(get_emotion)
    
    # We might need 'day' column for the app.py grouping
    df['day'] = df['review_datetime'].dt.day_name()
    
    return df

def train_ml_model(df):
    """Trains a simple Naive Bayes model on the dataset"""
    if df is None or df.empty or 'cleaned_text' not in df.columns or 'sentiment' not in df.columns:
        return None
        
    model = make_pipeline(TfidfVectorizer(max_features=1000), MultinomialNB())
    model.fit(df['cleaned_text'], df['sentiment'])
    return model

def predict_ml_sentiment(model, text):
    if model is None:
        return "Model not trained"
    cleaned = clean_text(text)
    return model.predict([cleaned])[0]
