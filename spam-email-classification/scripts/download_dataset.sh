#!/bin/bash

# This script downloads the spam email dataset from the specified URL and saves it to the raw data directory.

# Define the URL of the dataset
DATASET_URL="http://example.com/spam-email-dataset.zip"

# Define the output directory
OUTPUT_DIR="../data/raw"

# Create the output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

# Download the dataset
echo "Downloading dataset from $DATASET_URL..."
curl -L $DATASET_URL -o $OUTPUT_DIR/spam-email-dataset.zip

# Unzip the dataset
echo "Unzipping dataset..."
unzip $OUTPUT_DIR/spam-email-dataset.zip -d $OUTPUT_DIR

# Remove the zip file after extraction
echo "Cleaning up..."
rm $OUTPUT_DIR/spam-email-dataset.zip

echo "Dataset downloaded and extracted to $OUTPUT_DIR."