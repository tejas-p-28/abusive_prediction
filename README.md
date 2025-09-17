1. Create and activate a Python virtualenv (Python 3.10+ recommended):
```bash
python -m venv .venv
source .venv/bin/activate # Linux / macOS
.\.venv\Scripts\activate # Windows (PowerShell)

2.
pip install -r requirements.txt

3.
python src/data_prep.py --input data/raw/toxic_comments.csv --out data/processed/messages.parquet

4.
python src/models/train_message_classifier.py --input data/processed/messages.parquet --out models/message_clf.joblib

5.
python src/models/train_escalation_model.py --input data/processed/conversations.parquet --out models/escalation_clf.joblib

6.
uvicorn src.serve:app --reload --port 8000

7.
streamlit run webapp/streamlit_app.py