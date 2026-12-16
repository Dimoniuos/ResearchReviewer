import os

from dotenv import load_dotenv

load_dotenv()

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "")
MODEL = os.getenv("RESEARCH_REVIEWER_MODEL") or f"gpt://{FOLDER_ID}/qwen3.6-35b-a3b/latest"


def build_client():
    api_key = os.getenv("YANDEX_API_KEY")
    if not api_key or not FOLDER_ID:
        raise RuntimeError("Заполните YANDEX_API_KEY и YANDEX_FOLDER_ID в .env.")
    from openai import OpenAI

    return OpenAI(
        api_key=api_key,
        project=FOLDER_ID,
        base_url="https://ai.api.cloud.yandex.net/v1",
        timeout=30,
        max_retries=0,
    )
