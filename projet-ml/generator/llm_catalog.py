"""
llm_catalog.py — Gemini-powered semantic catalog generation.

Responsibilities (LLM scope, strictly limited):
  - Generate a named item catalog: {item_id (int) -> item_name (str)}
  - Generate a sparse co-occurrence affinity matrix: {i -> {j -> weight}}

Everything mathematical (distributions, sampling, planting) is in statistical_engine.py.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List, Tuple

from google import genai

logger = logging.getLogger(__name__)

AffinityMatrix = Dict[int, Dict[int, float]]
Catalog = Dict[int, str]


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(
    context: str,
    num_items: int,
    ground_truth_patterns: List[Dict],
) -> str:
    """
    Build a structured prompt with the four mandatory components:
      1. Application context
      2. Numeric parameters
      3. Ground-truth pattern semantics
      4. Output format
    """

    # ── Component 3: translate numeric patterns into semantic hints ──────────
    if ground_truth_patterns:
        pattern_hints = []
        for k, p in enumerate(ground_truth_patterns, start=1):
            ids = ", ".join(str(x) for x in p["itemset"])
            sup = p["target_support"]
            pattern_hints.append(
                f"  Pattern {k}: item IDs [{ids}] should be semantically related "
                f"and naturally co-occur (target frequency ≈ {sup:.0%} of transactions). "
                f"Give these items names that make their co-occurrence intuitive."
            )
        patterns_block = (
            "GROUND-TRUTH PATTERNS (semantic coherence required):\n"
            + "\n".join(pattern_hints)
        )
    else:
        patterns_block = "No specific ground-truth patterns."

    return f"""You are a data-generation assistant for academic pattern mining research.

== COMPONENT 1 — APPLICATION CONTEXT ==
{context}

== COMPONENT 2 — NUMERIC PARAMETERS ==
- Total distinct items : {num_items}
- Item IDs             : integers 1 to {num_items} (all must be present)

== COMPONENT 3 — GROUND-TRUTH PATTERN SEMANTICS ==
{patterns_block}

== COMPONENT 4 — OUTPUT FORMAT ==
Respond ONLY with a single valid JSON object.
No markdown fences, no preamble, no explanation — raw JSON only.

Required structure:
{{
  "items": {{
    "1": "<item name>",
    "2": "<item name>",
    ...
    "{num_items}": "<item name>"
  }},
  "affinities": [
    {{"i": <int>, "j": <int>, "weight": <float 0.0–1.0>}},
    ...
  ]
}}

Rules for "items":
- ALL {num_items} IDs from 1 to {num_items} must be present.
- Names: short (1–3 words), realistic for the context, globally unique.

Rules for "affinities":
- Only list pairs with weight > 0.3 (meaningful co-occurrence).
- Weight meaning: 1.0 = almost always together, 0.3 = mild affinity.
- At most 8 affinity pairs per item (keep the matrix sparse).
- List only (i, j) — NOT both (i, j) and (j, i). The matrix will be symmetrized.
- Items within the same ground-truth pattern must have mutual weight ≥ 0.7.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Gemini API call with retry
# ─────────────────────────────────────────────────────────────────────────────

def _call_gemini(prompt: str, model_name: str, max_retries: int = 3) -> str:
    """Call Gemini and return raw response text. Retries with exponential backoff."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set."
        )

    client = genai.Client(api_key=api_key)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Gemini API call (attempt %d/%d, model=%s) …", attempt, max_retries, model_name)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text
        except Exception as exc:
            logger.warning("Attempt %d failed: %s", attempt, exc)
            if attempt < max_retries:
                wait = 2 ** attempt
                logger.info("Retrying in %ds …", wait)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"Gemini API failed after {max_retries} attempts."
                ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# Response parsing
# ─────────────────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    """Remove accidental markdown code fences from LLM output."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines
            if not line.strip().startswith("```")
        ).strip()
    return text


def _parse_response(
    raw: str, num_items: int
) -> Tuple[Catalog, AffinityMatrix]:
    """
    Parse Gemini JSON into:
      catalog  : {item_id (int) -> name}
      affinity : {item_id -> {neighbor_id -> weight}}  — sparse, symmetric
    """
    text = _strip_fences(raw)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Gemini response is not valid JSON.\nFirst 500 chars:\n{raw[:500]}"
        ) from exc

    # ── Catalog ──────────────────────────────────────────────────────────────
    raw_items: Dict = data.get("items", {})
    catalog: Catalog = {}

    for k, v in raw_items.items():
        try:
            catalog[int(k)] = str(v).strip()
        except (ValueError, TypeError):
            logger.warning("Ignoring malformed catalog entry: %r -> %r", k, v)

    # Fill missing IDs with generic placeholders
    missing = [i for i in range(1, num_items + 1) if i not in catalog]
    if missing:
        logger.warning(
            "%d item(s) missing from LLM response — filled with generic names: %s …",
            len(missing), missing[:5],
        )
        for i in missing:
            catalog[i] = f"item_{i}"

    # ── Affinity matrix (symmetrized) ────────────────────────────────────────
    raw_affinities: List[Dict] = data.get("affinities", [])
    affinity: AffinityMatrix = {}

    for entry in raw_affinities:
        try:
            i = int(entry["i"])
            j = int(entry["j"])
            w = float(entry["weight"])
        except (KeyError, TypeError, ValueError):
            logger.warning("Skipping malformed affinity entry: %r", entry)
            continue

        if not (1 <= i <= num_items and 1 <= j <= num_items):
            logger.warning("Skipping out-of-range affinity: (%d, %d)", i, j)
            continue
        if i == j:
            continue

        w = max(0.0, min(1.0, w))  # clamp to [0, 1]

        affinity.setdefault(i, {})[j] = w
        affinity.setdefault(j, {})[i] = w  # symmetrize

    n_pairs = sum(len(v) for v in affinity.values()) // 2
    logger.info(
        "Catalog: %d items | Affinity: %d unique pairs", len(catalog), n_pairs
    )

    return catalog, affinity


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_catalog(
    context: str,
    num_items: int,
    ground_truth_patterns: List[Dict],
    model_name: str = "gemini-2.5-flash-preview-04-17",
) -> Tuple[Catalog, AffinityMatrix]:
    """
    Generate a named item catalog and co-occurrence affinity matrix via Gemini.

    Parameters
    ----------
    context : str
        Free-text description of the dataset domain (drives LLM creativity).
    num_items : int
        Number of distinct items. IDs will be 1..num_items.
    ground_truth_patterns : list[dict]
        Pattern configs from config["ground_truth"] — used only for semantic hints.
    model_name : str
        Gemini model identifier (set in config["gemini_model"]).

    Returns
    -------
    catalog : dict[int, str]
    affinity : dict[int, dict[int, float]]   sparse, symmetric
    """
    prompt = _build_prompt(context, num_items, ground_truth_patterns)
    logger.debug("Prompt sent to Gemini:\n%s", prompt)

    raw = _call_gemini(prompt, model_name)
    logger.debug("Raw Gemini response (first 800 chars):\n%s", raw[:800])

    return _parse_response(raw, num_items)
