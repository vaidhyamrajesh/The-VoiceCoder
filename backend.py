# backend/rewrite_service.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

WATSONX_API_KEY = os.getenv("WATSONX_API_KEY")
WATSONX_URL = os.getenv("WATSONX_URL")
WATSONX_MODEL = os.getenv("WATSONX_MODEL", "ibm/granite-13b-instruct-v2")

def extract_text(resp_json):
    try:
        if "output" in resp_json and isinstance(resp_json["output"], list):
            parts = []
            for item in resp_json["output"]:
                txt = item.get("content") or item.get("text") or item.get("generated_text")
                if isinstance(txt, str):
                    parts.append(txt)
            return "\n".join(parts).strip()
        if "generations" in resp_json:
            return "\n".join([g.get("text","") for g in resp_json["generations"]]).strip()
    except:
        pass
    return str(resp_json)

def rewrite_text(input_text: str, tone: str) -> str:
    analyze_prompt = (
        "Summarize the key facts in the following text:\n\n" + input_text
    )
    rewrite_prompt = (
        f"Rewrite the text in a **{tone}** tone while preserving meaning:\n\n{input_text}"
    )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {WATSONX_API_KEY}"
    }

    # Step 1: semantic summary
    payload1 = {"model": WATSONX_MODEL, "input": analyze_prompt, "max_output_tokens": 256}
    r1 = requests.post(f"{WATSONX_URL}/v1/generate", json=payload1, headers=headers)
    bullets = extract_text(r1.json()) if r1.status_code == 200 else ""

    # Step 2: rewrite
    final_prompt = rewrite_prompt + "\n\nFacts to keep:\n" + bullets
    payload2 = {"model": WATSONX_MODEL, "input": final_prompt, "max_output_tokens": 1024}
    r2 = requests.post(f"{WATSONX_URL}/v1/generate", json=payload2, headers=headers)

    return extract_text(r2.json()) if r2.status_code == 200 else input_text
