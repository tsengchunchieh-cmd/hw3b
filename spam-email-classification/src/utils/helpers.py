def clean_text(text):
    # Function to clean the input text by removing unwanted characters and formatting
    cleaned_text = text.strip().lower()
    return cleaned_text

def split_data(data, test_size=0.2):
    # Function to split the dataset into training and testing sets
    from sklearn.model_selection import train_test_split
    train_data, test_data = train_test_split(data, test_size=test_size)
    return train_data, test_data

def save_to_csv(data, file_path):
    # Function to save a DataFrame to a CSV file
    data.to_csv(file_path, index=False)

def load_from_csv(file_path):
    # Function to load a DataFrame from a CSV file
    import pandas as pd
    return pd.read_csv(file_path)