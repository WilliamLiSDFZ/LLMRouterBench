"""Independent OpenAI-compatible client for the local CLIProxy."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


def connect():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        if not os.getenv(key):
            raise SystemExit(f"Set {key} in LLMRouterBench/.env")
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"],
                    timeout=180, max_retries=2)
    return client, os.environ["LLM_MODEL"]


def generate(client, model, messages):
    fields = {"hypothesis": {"type": "string"}, "code": {"type": "string"}}
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    try:
        response = client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=8192,
            response_format={"type": "json_schema", "json_schema": {
                "name": "router", "strict": True, "schema": schema}},
        )
    except OpenAIError as exc:
        status = getattr(exc, "status_code", None) or type(exc).__name__
        raise SystemExit(f"CLIProxy request failed ({status}). Check the proxy and .env settings.") from None
    usage = response.usage
    tokens = usage.total_tokens if usage else None
    return response.choices[0].message.content or "", tokens
