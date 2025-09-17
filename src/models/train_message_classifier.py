import pandas as pd
import argparse
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer
import joblib

def main(input_file, output_file):
    # Load data
    df = pd.read_parquet(input_file)
    print(f"Loaded dataset with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Identify text column
    if "comment_text" not in df.columns:
        raise KeyError("Expected 'comment_text' column in the dataset!")

    text_col = "comment_text"

    # Define target columns (multi-label)
    label_cols = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
    for col in label_cols:
        if col not in df.columns:
            raise KeyError(f"Missing expected label column: {col}")

    print(f"Using the following label columns: {label_cols}")

    # Drop rows with missing text
    df = df.dropna(subset=[text_col])

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col],
        df[label_cols],
        test_size=0.2,
        random_state=42
    )

    # Load sentence transformer for embeddings
    print("Loading sentence transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Encode the text into embeddings
    print("Encoding training and test data...")
    X_train_emb = model.encode(X_train.tolist(), batch_size=32, show_progress_bar=True)
    X_test_emb = model.encode(X_test.tolist(), batch_size=32, show_progress_bar=True)

    # Use Logistic Regression for multi-label classification
    print("Training multi-label classifier...")
    base_clf = LogisticRegression(max_iter=1000)
    clf = MultiOutputClassifier(base_clf)
    clf.fit(X_train_emb, y_train)

    # Predict
    print("Evaluating model...")
    y_pred = clf.predict(X_test_emb)

    # Generate classification report for each label
    for i, col in enumerate(label_cols):
        print(f"\nReport for label: {col}")
        print(classification_report(y_test[col], y_pred[:, i]))

    # Save the model
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    joblib.dump({
        "embedding_model": 'all-MiniLM-L6-v2',
        "classifier": clf,
        "label_columns": label_cols
    }, output_file)

    print(f"Model saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a multi-label message classification model.")
    parser.add_argument("--input", required=True, help="Path to input parquet file")
    parser.add_argument("--out", required=True, help="Path to save trained model")
    args = parser.parse_args()

    main(args.input, args.out)
