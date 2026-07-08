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
MAX_RETRIES = 4
RETRY_BACKOFF_SECONDS = 5  # free tier rate limits are easy to hit; back off and retry once or twice

# Status codes worth retrying on:
# - 429: rate limited (free tier quota) -- transient, backing off usually clears it
# - 503: model temporarily overloaded on Google's side -- transient, unrelated to our usage
RETRYABLE_STATUS_CODES = {429, 503}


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
        try:
            response = requests.post(
                f"{url}?key={GEMINI_API_KEY}",
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException as e:
            # network-level failure (timeout, connection reset, etc.) -- also
            # worth retrying rather than failing the whole agent run outright
            last_error = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(f"Gemini API request failed after {MAX_RETRIES} retries: {last_error}")

        if response.status_code == 200:
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
            # 429 (rate limited) or 503 (model overloaded) -- both transient,
            # wait and retry rather than failing immediately. Free tier limits
            # are tight (as of mid-2026), and 503s are Google-side demand
            # spikes unrelated to anything we're doing -- both usually clear
            # within a few seconds to a couple minutes.
            last_error = response.text
            wait_time = RETRY_BACKOFF_SECONDS * attempt
            print(f"  [gemini_client] {response.status_code} on attempt {attempt}/{MAX_RETRIES}, "
                  f"retrying in {wait_time}s...")
            time.sleep(wait_time)
            continue

        raise RuntimeError(f"Gemini API error ({response.status_code}): {response.text}")

    raise RuntimeError(f"Gemini API failed after {MAX_RETRIES} retries: {last_error}")