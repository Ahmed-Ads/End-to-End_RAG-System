
import os

from dotenv import load_dotenv


def test_google_api_key_exists():
    load_dotenv()

    google_api_key = os.getenv("GOOGLE_API_KEY")

    assert google_api_key, "GOOGLE_API_KEY is missing from environment variables"
