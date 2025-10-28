import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the dataset
@st.cache
def load_data():
    data = pd.read_csv('data/spam.csv', encoding='latin-1')
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
    return data

data = load_data()

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data['message'], data['label'], test_size=0.2, random_state=42)

# Vectorize the text data
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# Make predictions
y_pred = model.predict(X_test_vectorized)

# Streamlit UI
st.title('Spam Email Classification')

st.write('## Project Overview')
st.write('This app classifies emails as spam or not spam using a Naive Bayes model.')

# Display model performance
st.write('## Model Performance')
st.write(f'Accuracy: {accuracy_score(y_test, y_pred):.2f}')
st.write(f'Precision: {precision_score(y_test, y_pred, pos_label='spam'):.2f}')
st.write(f'Recall: {recall_score(y_test, y_pred, pos_label='spam'):.2f}')
st.write(f'F1-score: {f1_score(y_test, y_pred, pos_label='spam'):.2f}')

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