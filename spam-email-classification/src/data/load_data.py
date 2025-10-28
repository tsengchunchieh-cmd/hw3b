import pandas as pd
import os

def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', '..', 'data', 'spam.csv')
    data = pd.read_csv(data_path, encoding='latin-1')
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
    data.dropna(subset=['message'], inplace=True)
    return data