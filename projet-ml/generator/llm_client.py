# llm_client.py
# ----------------------------------------------------------
# This file handles the connection to our local llama.cpp
# server (Qwen3.5-4B running on port 8081).
#
# It wraps the OpenAI Python library, which works because
# llama.cpp exposes an OpenAI-compatible API.
# We never connect to OpenAI's servers — everything stays local.
# ----------------------------------------------------------

import json
from openai import OpenAI


# --- Connection setup ---
client = OpenAI(
    base_url="http://localhost:8081/v1",
    api_key="not-needed"
)

MODEL_NAME = "local-model"

# Shared sampling parameters used by all calls.
# These come from official Qwen3.5 recommendations for non-thinking mode.
SAMPLING_PARAMS = dict(
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    extra_body={
        "top_k": 20,
        # Disable thinking mode — we want fast direct JSON responses,
        # not long reasoning chains before the answer
        "chat_template_kwargs": {"enable_thinking": False}
    }
)


def ask_llm(system_prompt, user_prompt, max_tokens=2048, stream=True):
    """
    Send a prompt to the local LLM and return the response text.

    Parameters:
        system_prompt (str): Instructions for the model (its role and rules).
        user_prompt (str):   The actual question or task.
        max_tokens (int):    Maximum number of tokens in the response.
        stream (bool):       If True (default), tokens are printed to the
                             terminal as they are generated so you can see
                             progress instead of a blank wait.

    Returns:
        str: The full response text, or None on error.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt}
    ]

    try:
        if stream:
            # --- Streaming mode ---
            # The server sends one token at a time as it generates.
            # We print each token immediately with flush=True so it
            # appears in the terminal right away instead of buffering.
            full_response = ""

            with client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=max_tokens,
                stream=True,
                **SAMPLING_PARAMS
            ) as response:
                for chunk in response:
                    # Each chunk contains at most one new token (or nothing)
                    token = chunk.choices[0].delta.content
                    if token is not None:
                        print(token, end="", flush=True)
                        full_response += token

            # Newline after all tokens have been printed
            print()
            return full_response

        else:
            # --- Non-streaming mode ---
            # Wait for the complete response before returning.
            # Use stream=False when you don't want any terminal output,
            # for example inside automated test loops.
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=max_tokens,
                stream=False,
                **SAMPLING_PARAMS
            )
            return response.choices[0].message.content

    except Exception as e:
        print(f"\n[llm_client] Error calling LLM: {e}")
        return None


def ask_llm_for_json(system_prompt, user_prompt, max_tokens=2048, stream=True):
    """
    Same as ask_llm() but also parses the response as JSON.

    Forces stream=True by default so you can see the JSON being
    generated token by token rather than waiting in silence.

    The model is instructed to return only JSON. This function
    strips any accidental markdown code fences (```json ... ```)
    that the model might add, then parses the result.

    Returns:
        dict or list: Parsed JSON object, or None if parsing fails.
    """

    # Append a hard reminder so the model doesn't add any explanation text
    json_system_prompt = (
        system_prompt
        + "\n\nIMPORTANT: Output ONLY valid JSON. "
          "No explanation, no markdown, no code fences."
    )

    print("[llm_client] Generating response:")
    raw_text = ask_llm(json_system_prompt, user_prompt, max_tokens, stream=stream)

    if raw_text is None:
        return None

    # Strip markdown code fences if the model added them despite instructions
    # e.g. ```json ... ``` or ``` ... ```
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]   # remove opening fence line
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]  # remove closing fence
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"[llm_client] JSON parsing failed: {e}")
        print(f"[llm_client] Raw response was:\n{raw_text}")
        return None


# --- Quick test ---
# Run: python llm_client.py
if __name__ == "__main__":
    print("Testing connection to local LLM server (streaming)...")
    result = ask_llm(
        system_prompt="You are a helpful assistant.",
        user_prompt="Reply with exactly: connection successful",
        stream=True
    )
    print(f"Full response captured: {result}")
