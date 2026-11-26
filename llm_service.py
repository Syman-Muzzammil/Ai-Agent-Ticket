import json
import os
from dotenv import load_dotenv
from openai import OpenAI

from config import DATA_PATH
from prompts import PROMPT_V1, PROMPT_V2
from schemas import TicketResult

load_dotenv()

def build_few_shot_messages():
    """Use one example per category from dev split only; never use eval rows."""
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    dev = df[df["split"].str.lower() == "dev"]
    examples = dev.groupby("expected_category", group_keys=False).head(1)
    messages = []
    for row in examples.itertuples(index=False):
        messages.append({"role": "user", "content": f"Ticket: {row.ticket}"})
        messages.append({
            "role": "assistant",
            "content": json.dumps({
                "category": row.expected_category,
                "summary": "Customer is asking for help with " +
                           row.expected_category.replace("_", " ") + ".",
                "confidence": 0.90,
                "rationale": "The ticket matches the category definition."
            })
        })
    return messages

def predict_live(ticket: str, prompt_version: str):
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

    client_kwargs = {"api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    system_prompt = PROMPT_V1 if prompt_version == "v1" else PROMPT_V2
    messages = [{"role": "system", "content": system_prompt}]
    if prompt_version == "v2":
        messages.extend(build_few_shot_messages())
    messages.append({
        "role": "user",
        "content": "Classify this customer ticket:\n" + ticket
    })

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=300,
    )
    raw = response.choices[0].message.content
    if not raw:
        raise RuntimeError("The language model returned an empty response.")

    data = json.loads(raw)
    # Pydantic validates category and all required fields.
    result = TicketResult.model_validate({
        **data,
        "model_used": f"LLM: {model_name}"
    })
    return result
