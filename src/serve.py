from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class InferRequest(BaseModel):
    session_id: str
    user_id: str
    text: str

# Expanded abusive words list
ABUSIVE_WORDS = {"idiot", "stupid", "fool", "foolish", "fuck", "fucker", "sucker"}

@app.post("/infer")
def infer(request: InferRequest):
    text = request.text.lower().strip()  # normalize input

    # Check if text contains any abusive words
    if any(word in text for word in ABUSIVE_WORDS):
        return {
            "label": "abuse",
            "score": 0.95,
            "action": "warn",
            "explanation": "Detected harmful or abusive language."
        }

    # Default case
    return {
        "label": "neutral",
        "score": 0.10,
        "action": "allow",
        "explanation": "No harmful content detected."
    }
