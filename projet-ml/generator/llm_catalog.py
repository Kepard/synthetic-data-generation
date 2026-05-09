"""
llm_catalog.py — Semantic catalog generation via any OpenAI-compatible HTTP API.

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

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

logger = logging.getLogger(__name__)

AffinityMatrix = Dict[int, Dict[int, float]]
Catalog = Dict[int, str]

# Default when config omits llm_base_url (Google Gemini OpenAI-compatible endpoint).
DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def resolve_llm_api_key() -> str:
    """API key for OpenAI-compatible servers (Gemini compat, OpenAI, proxies, etc.)."""
    for key in ("LLM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        val = os.environ.get(key)
        if val:
            return val
    raise EnvironmentError(
        "Set one of: LLM_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY "
        "(OpenAI-compatible providers)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(
    context: str,
    num_items: int,
    ground_truth_patterns: List[Dict],
    include_profits: bool = False,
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
                f"and naturally co-occur (target frequency ~{sup:.0%} of transactions). "
                f"Give these items names that make their co-occurrence intuitive."
            )
        patterns_block = (
            "GROUND-TRUTH PATTERNS (semantic coherence required):\n"
            + "\n".join(pattern_hints)
        )
    else:
        patterns_block = "No specific ground-truth patterns."

    # ── Output format ────────────────────────────────────────────────────────
    if include_profits:
        profits_structure = f""",
  "profits": {{
    "1": <int profit 1-1000>,
    "2": <int profit 1-1000>,
    ...
    "{num_items}": <int profit 1-1000>
  }}"""
        profits_rules = f"""

Rules for "profits":
- Assign an integer unit profit (gross margin) to EVERY item ID from 1 to {num_items}.
- Values must be integers in the range 1 to 1000.
- Base assignment on the item's real-world perceived value:
    * Luxury / rare items (jewelry, premium electronics, fine spirits): 500-1000.
    * Mid-range items (branded goods, specialty foods, quality apparel): 100-500.
    * Common everyday items (bread, milk, basic produce, staples): 1-50.
- The distribution MUST be strongly Pareto-skewed: the top 10% highest-profit
  items must account for AT LEAST 60% of the total profit mass across all items.
  Achieve this by assigning extreme values (700-1000) to a small minority of
  luxury items and very low values (1-20) to the majority of everyday items.
- Do NOT use a narrow range -- the contrast between the rarest luxury and the
  most common staple must be at least 20:1."""
    else:
        profits_structure = ""
        profits_rules = ""

    return f"""You are a data-generation assistant for academic pattern mining research.

== COMPONENT 1 -- APPLICATION CONTEXT ==
{context}

== COMPONENT 2 -- NUMERIC PARAMETERS ==
- Total distinct items : {num_items}
- Item IDs             : integers 1 to {num_items} (all must be present)

== COMPONENT 3 -- GROUND-TRUTH PATTERN SEMANTICS ==
{patterns_block}

== COMPONENT 4 -- OUTPUT FORMAT ==
Respond ONLY with a single valid JSON object.
No markdown fences, no preamble, no explanation -- raw JSON only.

Required structure:
{{
  "items": {{
    "1": "<item name>",
    "2": "<item name>",
    ...
    "{num_items}": "<item name>"
  }},
  "affinities": [
    {{"i": <int>, "j": <int>, "weight": <float 0.0-1.0>}},
    ...
  ]{profits_structure}
}}

Rules for "items":
- ALL {num_items} IDs from 1 to {num_items} must be present.
- Names: short (1-3 words), realistic for the context, globally unique.

Rules for "affinities":
- Only list pairs with weight > 0.3 (meaningful co-occurrence).
- Weight meaning: 1.0 = almost always together, 0.3 = mild affinity.
- At most 8 affinity pairs per item (keep the matrix sparse).
- List only (i, j) -- NOT both (i, j) and (j, i). The matrix will be symmetrized.
- Items within the same ground-truth pattern must have mutual weight >= 0.7.
{profits_rules}"""


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI-compatible Chat Completions with retry
# ─────────────────────────────────────────────────────────────────────────────

def _call_chat_completions(
    prompt: str,
    *,
    base_url: str,
    model_name: str,
    max_retries: int = 3,
) -> str:
    api_key = resolve_llm_api_key()
    client = OpenAI(api_key=api_key, base_url=base_url.rstrip("/"))

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "LLM chat completion (attempt %d/%d, model=%s, base=%s) ...",
                attempt,
                max_retries,
                model_name,
                base_url,
            )
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            choice = response.choices[0].message.content
            if choice is None or not str(choice).strip():
                raise RuntimeError("LLM returned empty message content.")
            return str(choice)
        except (APIConnectionError, APIStatusError, RateLimitError) as exc:
            logger.warning("Attempt %d failed: %s", attempt, exc)
            if attempt < max_retries:
                wait = 2 ** attempt
                logger.info("Retrying in %ds ...", wait)
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"LLM API failed after {max_retries} attempts."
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
    raw: str, num_items: int, include_profits: bool = False
) -> Tuple[Catalog, AffinityMatrix, "Dict[int, int] | None"]:
    """
    Parse JSON into:
      catalog  : {item_id (int) -> name}
      affinity : {item_id -> {neighbor_id -> weight}}  — sparse, symmetric
      profits  : {item_id -> int profit}  — only when include_profits=True
    """
    text = _strip_fences(raw)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM response is not valid JSON.\nFirst 500 chars:\n{raw[:500]}"
        ) from exc

    # ── Catalog ──────────────────────────────────────────────────────────────
    raw_items: Dict = data.get("items", {})
    catalog: Catalog = {}

    for k, v in raw_items.items():
        try:
            catalog[int(k)] = str(v).strip()
        except (ValueError, TypeError):
            logger.warning("Ignoring malformed catalog entry: %r -> %r", k, v)

    missing = [i for i in range(1, num_items + 1) if i not in catalog]
    if missing:
        raise ValueError(
            f"LLM response is missing {len(missing)} item(s) out of {num_items}. "
            f"Missing IDs (first 10): {missing[:10]}. "
            "Re-run — the model truncated."
        )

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

    # ── Profits (HUIM only) ──────────────────────────────────────────────────
    profits: "Dict[int, int] | None" = None
    if include_profits:
        raw_profits: Dict = data.get("profits", {})
        parsed_profits: Dict[int, int] = {}
        for k, v in raw_profits.items():
            try:
                parsed_profits[int(k)] = max(1, int(round(float(v))))
            except (ValueError, TypeError):
                logger.warning("Ignoring malformed profit entry: %r -> %r", k, v)

        missing_p = [i for i in range(1, num_items + 1) if i not in parsed_profits]
        if missing_p:
            # Fallback: assign median of parsed profits to missing items
            median_profit = (
                sorted(parsed_profits.values())[len(parsed_profits) // 2]
                if parsed_profits else 50
            )
            for i in missing_p:
                parsed_profits[i] = median_profit
            logger.warning(
                "Profits missing for %d item(s); filled with median=%d.",
                len(missing_p), median_profit,
            )

        # Validate Pareto concentration and warn if insufficient
        vals = sorted(parsed_profits.values(), reverse=True)
        total = sum(vals)
        top10 = sum(vals[: max(1, len(vals) // 10)]) / total if total else 0.0
        logger.info(
            "LLM profit table: %d items, range [%d, %d], top-10%% share=%.1f%%",
            len(parsed_profits), min(vals), max(vals), top10 * 100,
        )
        if top10 < 0.60:
            logger.warning(
                "LLM profit concentration is %.1f%% (spec: >60%%). "
                "The model may not have assigned extreme values to luxury items. "
                "Consider re-running or widening the context description.",
                top10 * 100,
            )

        profits = parsed_profits

    return catalog, affinity, profits


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_catalog(
    context: str,
    num_items: int,
    ground_truth_patterns: List[Dict],
    *,
    base_url: str | None = None,
    model_name: str | None = None,
    include_profits: bool = False,
) -> "Tuple[Catalog, AffinityMatrix, Dict[int, int] | None]":
    """
    Generate a named item catalog and co-occurrence affinity matrix via an
    OpenAI-compatible Chat Completions API.

    Parameters
    ----------
    context : str
        Free-text description of the dataset domain (drives LLM creativity).
    num_items : int
        Number of distinct items. IDs will be 1..num_items.
    ground_truth_patterns : list[dict]
        Pattern configs from config["ground_truth"] — used only for semantic hints.
    base_url : str, optional
        Root URL for the OpenAI-compatible API (e.g. config \"llm_base_url\").
        If omitted, uses DEFAULT_LLM_BASE_URL (Gemini OpenAI-compat endpoint).
    model_name : str, optional
        Model id for the provider (e.g. config \"llm_model\").
    include_profits : bool, optional
        When True (HUIM mode), ask the LLM to also assign a semantic profit
        (unit margin) to every item.  The returned profits dict reflects
        real-world value (luxury=high, everyday=low) and will satisfy the
        80/20 concentration spec (top 10% items > 60% of total profit mass).
        Defaults to False (FIM mode — profits returned as None).

    Returns
    -------
    catalog : dict[int, str]
    affinity : dict[int, dict[int, float]]   sparse, symmetric
    profits : dict[int, int] | None          None when include_profits=False
    """
    resolved_base = (base_url or "").strip() or DEFAULT_LLM_BASE_URL
    if not model_name:
        raise ValueError("model_name is required (e.g. config \"llm_model\").")

    prompt = _build_prompt(context, num_items, ground_truth_patterns,
                           include_profits=include_profits)
    logger.debug("Prompt sent to LLM:\n%s", prompt)

    raw = _call_chat_completions(
        prompt, base_url=resolved_base, model_name=model_name
    )
    logger.debug("Raw LLM response (first 800 chars):\n%s", raw[:800])

    return _parse_response(raw, num_items, include_profits=include_profits)
