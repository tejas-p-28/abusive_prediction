import argparse
import os
import pandas as pd
from loguru import logger
import re

# ------------------ Utility Functions ------------------ #

def clean_text(text: str) -> str:
    """
    Clean the comment text:
    - Lowercase text
    - Remove extra whitespace
    - Remove newlines
    - Remove special characters
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)  # replace multiple spaces/newlines with single space
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation except words and spaces
    return text.strip()

def combine_labels(row, toxic_cols):
    """
    Combine multiple toxicity flags into one binary label:
    - 1 if any toxic column is 1
    - 0 otherwise
    """
    return 1 if any(row[col] == 1 for col in toxic_cols) else 0

# ------------------ Main Script ------------------ #

def main(input_file, output_dir):
    logger.info(f"Reading raw toxic comments data from: {input_file}")
    
    # Read CSV
    df = pd.read_csv(input_file)

    # Expected columns
    expected_cols = [
        'id', 'comment_text', 'toxic', 'severe_toxic',
        'obscene', 'threat', 'insult', 'identity_hate'
    ]
    
    # Validate columns
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        raise SystemExit(f"Error: Missing required columns: {missing}")
    logger.info("All required columns found.")

    # Clean text
    logger.info("Cleaning comment_text...")
    df['clean_text'] = df['comment_text'].apply(clean_text)

    # Combine toxicity columns into one label
    toxic_cols = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
    df['label'] = df.apply(lambda row: combine_labels(row, toxic_cols), axis=1)

    # Select only necessary columns
    df_processed = df[['id', 'clean_text', 'label']]

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'conversations.parquet')

    # Save to parquet format
    logger.info(f"Saving processed dataset to: {output_path}")
    df_processed.to_parquet(output_path, index=False)

    logger.success("Data preparation complete! Processed file ready for training.")

# ------------------ CLI ------------------ #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare toxic comment dataset for AI Safety POC")
    parser.add_argument('--input', required=True, help='Path to raw toxic comments CSV file')
    parser.add_argument('--out', required=True, help='Directory to save processed parquet file')
    args = parser.parse_args()

    main(args.input, args.out)
