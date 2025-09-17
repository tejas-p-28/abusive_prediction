# src/models/train_escalation_model.py
"""
Train a simple escalation detector that consumes message-level scores to predict conversation escalation.

Usage:
    python src/models/train_escalation_model.py --input data/processed/conversations.parquet \
        --out models/escalation_clf.joblib

Expectations:
- conversations.parquet should include: session_id, turn_index, context, escalation_label (0/1)
- Ideally it also has `message_scores` column (a list of floats). If not present, the script will
  generate fallback scores from message text using a small abusive-lexicon heuristic.
"""
import argparse
import ast
import os
import sys
import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.config import CONTEXT_WINDOW, MODEL_DIR


DEFAULT_ABUSE_LEXICON = [
    "idiot", "stupid", "kill", "suicide", "die", "hate", "shut up", "dumb",
    "trash", "bastard", "f**k", "f***", "asshole", "moron"
]


def compute_features(scores, window=CONTEXT_WINDOW):
    """
    Compute simple aggregated features from a list of scores for the last `window` turns.
    Returns: [mean, std, last, slope]
    """
    if scores is None:
        arr = np.array([], dtype=float)
    else:
        arr = np.array(scores[-window:], dtype=float)
    if arr.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    mean = float(arr.mean())
    std = float(arr.std())
    last = float(arr[-1])
    slope = 0.0
    if arr.size > 1:
        x = np.arange(arr.size)
        slope = float(np.polyfit(x, arr, 1)[0])
    return [mean, std, last, slope]


def score_from_text(text: str, lexicon=DEFAULT_ABUSE_LEXICON):
    """
    Very small heuristic scorer: counts abusive keyword occurrences and normalizes by token count.
    Produces score in [0.0, 1.0].
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0
    t = text.lower()
    tokens = t.split()
    if len(tokens) == 0:
        return 0.0
    count = 0
    for w in lexicon:
        # simple substring match on lowercased text (fast, demo-quality)
        count += t.count(w)
    raw = count / len(tokens)
    return float(min(max(raw, 0.0), 1.0))


def parse_message_scores(val):
    """
    Robust parser for the message_scores column which could be:
     - Python list object
     - string representation of a list (e.g., "[0.1, 0.9]")
     - None / NaN
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (list, tuple, np.ndarray)):
        return list(val)
    if isinstance(val, str):
        v = val.strip()
        if v == "":
            return None
        # try literal eval for "['x','y']" or "[0.1, 0.2]"
        try:
            parsed = ast.literal_eval(v)
            if isinstance(parsed, (list, tuple, np.ndarray)):
                return list(parsed)
        except Exception:
            # fall through — not a literal list
            return None
    return None


def build_feature_matrix(df: pd.DataFrame, lexicon=None):
    """
    For each row in df create an aggregated feature vector using `message_scores` if present,
    otherwise generate message-level scores from `context` text using a fallback lexicon heuristic.
    """
    lexicon = lexicon or DEFAULT_ABUSE_LEXICON
    X = []
    y = []

    for idx, row in df.iterrows():
        # prefer explicit `message_scores` column
        msg_scores = None
        if 'message_scores' in row.index:
            msg_scores = parse_message_scores(row['message_scores'])

        if msg_scores is None:
            # fallback: split 'context' into messages and score each
            context = row.get('context', '')
            # assume \n separators were used by preprocessing; fallback to splitting by ' \\n ' too
            if isinstance(context, str) and ('\n' in context or '\\n' in context):
                parts = [p.strip() for p in context.replace('\\n', '\n').split('\n') if p.strip()]
            else:
                # last-resort: just treat the whole context as a single message
                parts = [str(context).strip()] if str(context).strip() else []

            if not parts:
                msg_scores = [0.0]
            else:
                msg_scores = [score_from_text(p, lexicon) for p in parts]

        feat = compute_features(msg_scores)
        X.append(feat)
        y_val = row.get('escalation_label', None)
        if y_val is None:
            logger.warning(f"Row {idx} missing escalation_label — skipping.")
            continue
        y.append(int(y_val))

    if not X or not y:
        raise RuntimeError("No training examples created. Check your input file and labels.")

    return np.array(X, dtype=float), np.array(y, dtype=int)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to conversations.parquet (processed).')
    parser.add_argument('--out', default=os.path.join(MODEL_DIR, 'escalation_clf.joblib'),
                        help='Where to save the trained escalation model (.joblib)')
    parser.add_argument('--lexicon', default=None,
                        help='Optional comma-separated lexicon to use as fallback for scoring (simple demo).')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    logger.info("Loading dataset from %s", args.input)
    try:
        df = pd.read_parquet(args.input)
    except Exception as e:
        logger.error("Failed to load parquet input: %s", e)
        sys.exit(1)

    if 'escalation_label' not in df.columns:
        logger.error("conversations.parquet must include escalation_label (0/1) for supervised training")
        sys.exit(1)

    lex = None
    if args.lexicon:
        lex = [w.strip().lower() for w in args.lexicon.split(',') if w.strip()]
        logger.info("Using custom lexicon of %d tokens for fallback scoring.", len(lex))

    logger.info("Building feature matrix (this may take a moment for large files)...")
    try:
        X, y = build_feature_matrix(df, lexicon=lex)
    except Exception as e:
        logger.exception("Failed to build features: %s", e)
        sys.exit(1)

    logger.info("Feature matrix shape: %s ; Labels shape: %s", X.shape, y.shape)

    # Ensure we have at least two classes
    unique_classes = np.unique(y)
    if unique_classes.size < 2:
        logger.error("Need at least two classes in escalation_label to train. Found: %s", unique_classes)
        sys.exit(1)

    # Train / validation split (fall back to non-stratified if stratify fails)
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
    except ValueError:
        logger.warning("Stratified split failed (likely small class counts). Doing a regular split instead.")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.15, random_state=42
        )

    logger.info("Training LogisticRegression (balanced class weights)...")
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X_train, y_train)

    logger.info("Evaluating on validation set...")
    preds = clf.predict(X_val)
    report = classification_report(y_val, preds)
    print("\n=== Validation classification report ===\n")
    print(report)
    print("=======================================\n")

    save_obj = {
        'model_state': clf,
        'feature_names': ['mean_score', 'std_score', 'last_score', 'slope'],
        'context_window': CONTEXT_WINDOW
    }
    joblib.dump(save_obj, args.out)
    logger.success("Saved escalation classifier to %s", args.out)
