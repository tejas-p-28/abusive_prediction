import re
import logging
import json
from loguru import logger
from typing import Dict


# simple PII scrubbing patterns (demo-quality)
_email_re = re.compile(r"[\w\.-]+@[\w\.-]+")
_phone_re = re.compile(r"\+?\d[\d\s-]{6,}\d")
_url_re = re.compile(r"https?://\S+|www\.\S+")




def scrub_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
        text = _email_re.sub("[EMAIL]", text)
        text = _phone_re.sub("[PHONE]", text)
        text = _url_re.sub("[URL]", text)
    return text




def safe_load_json(path: str) -> Dict:
    try:
        with open(path, "r", encoding="utf8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load json {path}: {e}")
        return {}