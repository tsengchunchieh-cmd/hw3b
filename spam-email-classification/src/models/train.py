import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.data.load_data import load_data

def train_model():
    # Load the dataset
    data = load_data()

    # Prepare data for CountVectorizer
    X = data['message']
    y = data['label']

    # Vectorize the text data
    vectorizer = CountVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    # Handle small datasets for train_test_split
    if X_vectorized.shape[0] < 2:
        print("Warning: Dataset is too small for train_test_split. Training on entire dataset.")
        X_train, y_train = X_vectorized, y
        X_test, y_test = X_vectorized, y # For evaluation, use the same data
    else:
        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.5, random_state=42)

    # Initialize and train the Naive Bayes model
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Make predictions on the test data
    y_pred = model.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label='spam', zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label='spam', zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label='spam', zero_division=0)

    print(f"Model Accuracy: {accuracy:.2f}")
    print(f"Model Precision: {precision:.2f}")
    print(f"Model Recall: {recall:.2f}")
    print(f"Model F1-score: {f1:.2f}")

    # Save the trained model and vectorizer
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, '..', '..', 'model.pkl')
    vectorizer_path = os.path.join(base_dir, '..', '..', 'vectorizer.pkl')

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {vectorizer_path}")

    return model, vectorizer

if __name__ == '__main__':
    train_model()