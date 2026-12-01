from dotenv import load_dotenv
import os
from openai import OpenAI
import openai
load_dotenv(override=True)

def load_env_variable():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing in .env file.")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return api_key, model_name

def make_client(api_key, **options):
    return OpenAI(api_key=api_key, **options)

def first_call(api_key, model_name):
    try:
        client = make_client(api_key=api_key, timeout=0.01)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": "Hello!"
                }
            ]
        )
    except openai.OpenAIError as exc:
        status = getattr(exc, "status_code", None)
        print(f"{type(exc).__name__:22}| status={status}")
    # print(response)

if __name__ == "__main__":
    api_key, model_name = load_env_variable()
    first_call(api_key, model_name)