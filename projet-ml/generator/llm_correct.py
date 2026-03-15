# llm_correct.py
# ----------------------------------------------------------
# LLM Call 3 — Iterative Parameter Correction
#
# This script is called ONLY when validate.py reports that
# the generated dataset fails one or more statistical checks.
#
# It sends the validation failure report to the LLM and asks
# for corrected generator parameters. The corrected parameters
# are then patched back into the config file.
#
# The main loop (in generate.py) will:
#   1. Generate dataset
#   2. Validate
#   3. If failed → call this script → re-generate → validate again
#   4. Repeat up to max_rounds times
#
# Run: called automatically by generate.py, not directly.
# ----------------------------------------------------------

import json
import os
from llm_client import ask_llm_for_json


def load_json(path):
    """Load a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def save_json(data, path):
    """Save a Python object as a JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def build_correction_prompt(validation_report, current_params):
    """
    Build a prompt that explains what went wrong and asks the
    LLM to suggest corrected parameter values.

    Parameters:
        validation_report (dict): Output from validate.py containing
                                  which checks failed and the measured values.
        current_params (dict):    The distribution parameters currently in use.

    Returns:
        str: The prompt text to send to the LLM.
    """

    # Format the failures into readable text
    failure_lines = []
    for check_name, check_result in validation_report.get("failures", {}).items():
        measured = check_result.get("measured")
        required = check_result.get("required")
        problem  = check_result.get("problem", "")
        failure_lines.append(
            f"- {check_name}: measured={measured}, required={required} → {problem}"
        )

    failures_text = "\n".join(failure_lines) if failure_lines else "Unknown failures."

    prompt = f"""
A synthetic dataset generation run failed these statistical validation checks:

{failures_text}

Current generator parameters:
{json.dumps(current_params, indent=2)}

Parameter meanings:
- zipf_exponent: controls how skewed item frequency is. Higher = more skewed (more realistic). Range: [0.5, 3.0]. Should produce alpha in [1.5, 3.0] on a log-log plot.
- length_n and length_p: parameters for the negative binomial distribution of transaction lengths. Higher n = longer average sessions. Lower p = more variance (more right-skewed). Should produce skewness > 1.
- noise_ratio: fraction of transactions with no planted pattern (0.0 to 0.6).

Suggest corrected values for the parameters that need adjustment.
Only include parameters that need to change.

Output a JSON object like this:
{{
  "zipf_exponent": 1.8,
  "length_n": 6,
  "length_p": 0.4,
  "correction_rationale": "one sentence explaining what was changed and why"
}}

Output ONLY this JSON object. Nothing else.
"""
    return prompt.strip()


def apply_corrections(config, corrections):
    """
    Apply the LLM-suggested corrections to the config dictionary.

    We only update fields that the LLM explicitly returned.
    We never blindly overwrite the whole config.

    Parameters:
        config (dict):      The current config dictionary.
        corrections (dict): The corrections from the LLM.

    Returns:
        dict: Updated config with corrections applied.
    """

    dist_params = config.get("distribution_parameters", {})

    # Apply each correction if it exists in the response
    if "zipf_exponent" in corrections:
        dist_params["zipf_exponent"] = corrections["zipf_exponent"]
        print(f"[llm_correct] Updated zipf_exponent → {corrections['zipf_exponent']}")

    if "length_n" in corrections:
        dist_params["length_n"] = corrections["length_n"]
        print(f"[llm_correct] Updated length_n → {corrections['length_n']}")

    if "length_p" in corrections:
        dist_params["length_p"] = corrections["length_p"]
        print(f"[llm_correct] Updated length_p → {corrections['length_p']}")

    if "noise_ratio" in corrections:
        config["structural_parameters"]["noise_ratio"] = corrections["noise_ratio"]
        print(f"[llm_correct] Updated noise_ratio → {corrections['noise_ratio']}")

    # Log the rationale if provided
    if "correction_rationale" in corrections:
        print(f"[llm_correct] Rationale: {corrections['correction_rationale']}")

    # Save the rationale in the config for reproducibility
    if "correction_history" not in config:
        config["correction_history"] = []
    config["correction_history"].append(corrections)

    config["distribution_parameters"] = dist_params
    return config


def correct_parameters(config_path, validation_report_path):
    """
    Main function: load config and validation report, ask LLM for
    corrections, apply them, and save the updated config.

    Parameters:
        config_path (str):             Path to the config JSON file to update.
        validation_report_path (str):  Path to the validation report from validate.py.

    Returns:
        dict: The updated config, or None if something failed.
    """

    print("[llm_correct] Loading config and validation report...")
    config            = load_json(config_path)
    validation_report = load_json(validation_report_path)

    # Check if there are actually failures to correct
    if validation_report.get("passed", True):
        print("[llm_correct] Validation passed — no corrections needed.")
        return config

    failures = validation_report.get("failures", {})
    print(f"[llm_correct] Found {len(failures)} failing checks: {list(failures.keys())}")

    # Extract the distribution parameters to send to the LLM
    current_params = config.get("distribution_parameters", {})

    print("[llm_correct] Building correction prompt...")
    prompt = build_correction_prompt(validation_report, current_params)

    system_prompt = (
        "You are a parameter tuning assistant for synthetic dataset generation. "
        "You analyze statistical validation failures and suggest corrected parameters. "
        "Always output only valid JSON."
    )

    print("[llm_correct] Calling LLM for corrections...")
    corrections = ask_llm_for_json(system_prompt, prompt, max_tokens=300)

    if corrections is None:
        print("[llm_correct] ERROR: LLM returned no valid JSON.")
        return None

    print("[llm_correct] Applying corrections to config...")
    updated_config = apply_corrections(config, corrections)

    # Save the updated config back to disk
    save_json(updated_config, config_path)
    print(f"[llm_correct] Updated config saved to: {config_path}")

    return updated_config


# --- Example usage (for testing this file directly) ---
if __name__ == "__main__":

    # This simulates what generate.py would pass after a failed validation
    # In normal use, validate.py writes this file automatically

    DUMMY_REPORT_PATH = "/tmp/dummy_validation_report.json"
    CONFIG_PATH       = "config_huim.json"

    # Create a fake failed validation report for testing
    dummy_report = {
        "passed": False,
        "failures": {
            "power_law_alpha": {
                "measured": 1.1,
                "required": "between 1.5 and 3.0",
                "problem": "Item support distribution is too uniform (not skewed enough)"
            },
            "length_skewness": {
                "measured": 0.4,
                "required": "greater than 1.0",
                "problem": "Transaction lengths are too symmetric, should be right-skewed"
            }
        }
    }

    save_json(dummy_report, DUMMY_REPORT_PATH)

    print("=== Testing LLM correction (dummy validation failure) ===")
    result = correct_parameters(CONFIG_PATH, DUMMY_REPORT_PATH)

    if result:
        print("\n--- Updated distribution parameters ---")
        print(json.dumps(result.get("distribution_parameters", {}), indent=2))
        if "correction_history" in result:
            print("\n--- Correction history ---")
            for entry in result["correction_history"]:
                print(f"  {entry}")
