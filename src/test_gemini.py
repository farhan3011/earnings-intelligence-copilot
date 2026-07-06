"""
Quick sanity check -- confirms the Gemini API key works before we build
any real agents on top of it.

Run with: python -m src.test_gemini
"""
import requests

from src.config import GEMINI_API_KEY

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

if __name__ == "__main__":
    if not GEMINI_API_KEY:
        print("GEMINI_API_KEY is not set in your .env file. Add it and try again.")
        raise SystemExit(1)

    response = requests.post(
        f"{GEMINI_URL}?key={GEMINI_API_KEY}",
        headers={"Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": "Say hello in exactly 5 words."}]}]},
        timeout=15,
    )

    print(f"Status code: {response.status_code}")

    if response.status_code == 200:
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        print(f"Gemini says: {text}")
        print("\nAPI key works correctly!")
    else:
        print(f"Error response: {response.text}")