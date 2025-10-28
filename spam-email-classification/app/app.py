import os
import streamlit as st
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.write("Loading data...")
st.write(os.getcwd())
st.write("Files:", os.listdir(os.path.dirname(__file__)))

# Load the dataset
@st.cache_data
def load_data():
    base_path = os.path.dirname(os.path.abspath(__file__))  # path of current file
    data_path = os.path.join(base_path, "../data/spam.csv")  # go up one level if needed
    st.write("Loading from:", data_path)
    data = pd.read_csv(data_path, encoding="latin-1")
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
    return data

data = load_data()

# Load the trained model and vectorizer
@st.cache_data
def load_model_and_vectorizer():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, '..', 'model.pkl')
    vectorizer_path = os.path.join(base_dir, '..', 'vectorizer.pkl')
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

model, vectorizer = load_model_and_vectorizer()

# Since we are loading a pre-trained model, we don't need to split and train here.
# However, for displaying performance metrics, we need some data.
# We will load the data and make predictions for display purposes.
data = load_data()
X = data['message']
y = data['label']
X_vectorized = vectorizer.transform(X)
y_pred = model.predict(X_vectorized)

# Streamlit UI
st.title('Spam Email Classification')

st.write('## Project Overview')
st.write('This app classifies emails as spam or not spam using a Naive Bayes model.')

# Display model performance
st.write('## Model Performance')
st.write(f'Accuracy: {accuracy_score(y, y_pred):.2f}')
st.write(f'Precision: {precision_score(y, y_pred, pos_label='spam'):.2f}')
st.write(f'Recall: {recall_score(y, y_pred, pos_label='spam'):.2f}')
st.write(f'F1-score: {f1_score(y, y_pred, pos_label='spam'):.2f}')

# Interactive prediction
st.write('## Try it yourself!')
user_input = st.text_area('Enter an email message to classify:')
if st.button('Classify'):
    if user_input:
        input_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(input_vectorized)
        st.write(f'The message is classified as: **{prediction[0]}**')
    else:
        st.write('Please enter a message to classify.')