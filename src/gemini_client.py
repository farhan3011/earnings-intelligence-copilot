"""
Thin, shared wrapper around the Gemini API. All agents call through this
rather than hitting requests.post directly, so model name, error handling,
and retry logic live in exactly one place.
"""
import time
import requests

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME

GEMINI_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 5  # free tier rate limits are easy to hit; back off and retry once or twice


def generate(prompt: str, temperature: float = 0.2) -> str:
    """
    Sends a single prompt to Gemini and returns the plain text response.

    temperature is kept low (0.2) by default -- for an earnings analysis
    tool we want consistent, grounded answers, not creative variation.
    """
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")

    url = GEMINI_URL_TEMPLATE.format(model=GEMINI_MODEL_NAME)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        response = requests.post(
            f"{url}?key={GEMINI_API_KEY}",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        if response.status_code == 200:
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

        if response.status_code == 429 and attempt < MAX_RETRIES:
            # Rate limited -- wait and retry rather than failing immediately.
            # Free tier limits are tight (10 req/min as of mid-2026), so this
            # matters a lot more than it would on a paid tier.
            last_error = response.text
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            continue

        raise RuntimeError(f"Gemini API error ({response.status_code}): {response.text}")

    raise RuntimeError(f"Gemini API failed after {MAX_RETRIES} retries: {last_error}")