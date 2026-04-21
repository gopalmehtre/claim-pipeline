"""
Thin wrapper around the OpenAI SDK configured for Google Gemini.
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

_client: OpenAI | None = None

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        _client = OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
    return _client


def call_llm(
    system_prompt: str,
    user_content: list | str,
    max_tokens: int = 2048,
    model: str = "gemini-1.5-flash",
) -> str:
    """
    Call the Gemini API via the OpenAI-compatible endpoint.

    user_content can be:
      - a plain string
      - a list of content blocks (text + image_url for vision)
    """
    client = get_client()

    if isinstance(user_content, str):
        user_content = [{"type": "text", "text": user_content}]

    response = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )
    return response.choices[0].message.content


def call_llm_json(
    system_prompt: str,
    user_content: list | str,
    max_tokens: int = 2048,
) -> dict:
    """
    Like call_llm but parses the response as JSON.
    Strips markdown fences if present.
    """
    raw = call_llm(system_prompt, user_content, max_tokens)
    # Strip ```json ... ``` fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt to extract first JSON object/array
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise ValueError(f"LLM did not return valid JSON:\n{raw}")
