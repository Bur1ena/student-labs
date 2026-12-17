import os
from openai import OpenAI

def call_llm(system: str, user: str) -> str:
    client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio")
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "qwen2.5-7b-instruct"),
        temperature=0.1,
        max_tokens=500,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content