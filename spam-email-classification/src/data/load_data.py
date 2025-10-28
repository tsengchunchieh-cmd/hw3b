def load_data(url):
    import pandas as pd

    # Load the dataset from the specified URL
    data = pd.read_csv(url)

    # Preprocess the data (e.g., handle missing values, encode categorical variables)
    data.dropna(inplace=True)

    return data

def preprocess_data(data):
    # Example preprocessing steps
    # Convert labels to binary (spam = 1, not spam = 0)
    data['label'] = data['label'].map({'spam': 1, 'ham': 0})

    # Additional preprocessing can be added here

    return data