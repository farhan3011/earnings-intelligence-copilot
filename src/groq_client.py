"""
Thin, shared wrapper around the Groq API -- mirrors gemini_client.py's
interface (a single generate(prompt, temperature) -> str function) so
agents can swap providers with a one-line import change, nothing else.

Groq serves open-source models (Llama, Qwen, etc.) at high speed with a
much more generous free tier than Gemini's, which matters for running
batch eval workloads (10-30 questions x 2-3 LLM calls each) without
hitting a daily request ceiling.
"""
import time
import requests

from src.config import GROQ_API_KEY, GROQ_MODEL_NAME

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 4
RETRY_BACKOFF_SECONDS = 5

# Groq uses OpenAI-compatible error codes:
# - 429: rate limited -- transient, back off and retry
# - 503: model temporarily overloaded -- transient, unrelated to our usage
RETRYABLE_STATUS_CODES = {429, 503}


def generate(prompt: str, temperature: float = 0.2) -> str:
    """
    Sends a single prompt to Groq (OpenAI-compatible chat completions API)
    and returns the plain text response. Same signature as gemini_client's
    generate() so callers don't need to change beyond the import line.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    payload = {
        "model": GROQ_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                GROQ_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS
            )
        except requests.exceptions.RequestException as e:
            last_error = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise RuntimeError(f"Groq API request failed after {MAX_RETRIES} retries: {last_error}")

        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
            last_error = response.text
            wait_time = RETRY_BACKOFF_SECONDS * attempt
            print(f"  [groq_client] {response.status_code} on attempt {attempt}/{MAX_RETRIES}, "
                  f"retrying in {wait_time}s...")
            time.sleep(wait_time)
            continue

        raise RuntimeError(f"Groq API error ({response.status_code}): {response.text}")

    raise RuntimeError(f"Groq API failed after {MAX_RETRIES} retries: {last_error}")