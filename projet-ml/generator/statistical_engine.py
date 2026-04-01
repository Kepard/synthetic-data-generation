"""
statistical_engine.py — Declarative, mathematically precise FIM dataset generator.

No LLM calls. All distributions, sampling, and planting are exact.

Generation pipeline
-------------------
1. Item base probabilities   → power-law (Zipf-like) over 1..m
2. Transaction lengths        → log-normal (right-skewed, skewness > 1)
3. Pattern assignment         → deterministic selection of transaction indices
4. Transaction sampling       → affinity-boosted weighted sampling (no replacement)
5. Output                     → SPMF .dat + _groundtruth.json

Key design constraints (from project spec)
------------------------------------------
- Item support distribution must follow a power law: α ∈ [1.5, 3.0].
- Transaction lengths must be right-skewed (skewness > 1).
- Planted pattern support error must be < 0.05.
- Density error must be < 15 %.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

AffinityMatrix = Dict[int, Dict[int, float]]
Catalog = Dict[int, str]
Transaction = List[int]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _lognormal_mu(mean: float, sigma: float) -> float:
    """
    Given desired mean and sigma of the log-normal,
    return mu of the underlying normal: E[X] = exp(mu + sigma²/2).
    """
    return math.log(max(mean, 1e-9)) - 0.5 * sigma ** 2


# ─────────────────────────────────────────────────────────────────────────────
# FIMGenerator
# ─────────────────────────────────────────────────────────────────────────────

class FIMGenerator:
    """
    Configurable synthetic FIM dataset generator.

    Parameters
    ----------
    config : dict
        Parsed JSON config (see config_fim_example.json).
    catalog : dict[int, str]
        Item ID → human-readable name (from LLM or generic).
    affinity : dict[int, dict[int, float]]
        Sparse symmetric affinity matrix from LLM.
    """

    # Multiplicative boost cap: an item's probability cannot be boosted beyond
    # AFFINITY_BOOST_CAP × its base probability via affinity alone.
    AFFINITY_BOOST_CAP: float = 3.0

    def __init__(
        self,
        config: Dict,
        catalog: Catalog,
        affinity: AffinityMatrix,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.affinity = affinity

        self.rng = np.random.default_rng(config.get("seed", None))

        self.n: int = config["num_transactions"]
        self.m: int = config["num_items"]
        self.noise_ratio: float = float(config.get("noise_ratio", 0.0))
        self.ground_truth_cfg: List[Dict] = config.get("ground_truth", [])

        self.avg_length: float = self._resolve_avg_length()

    # ── Config resolution ────────────────────────────────────────────────────

    def _resolve_avg_length(self) -> float:
        """
        Density takes precedence over avg_length when both are specified.
        Warns if the two are inconsistent (>15 % relative error).
        """
        density = self.config.get("density", None)
        avg_length = self.config.get("avg_length", None)

        if density is not None:
            implied = density * self.m
            if avg_length is not None:
                rel_err = abs(implied - avg_length) / max(avg_length, 1e-9)
                if rel_err > 0.15:
                    logger.warning(
                        "density=%.4f implies avg_length=%.2f but avg_length=%.2f "
                        "was also given (%.0f%% discrepancy). Using density.",
                        density, implied, avg_length, rel_err * 100,
                    )
            return float(np.clip(implied, 1.0, self.m))

        if avg_length is not None:
            return float(np.clip(avg_length, 1.0, self.m))

        raise ValueError("Config must specify at least one of 'density' or 'avg_length'.")

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def generate(self) -> Tuple[List[Transaction], Dict]:
        """
        Generate the full FIM dataset.

        Returns
        -------
        transactions : list[list[int]]
            Each sub-list is a sorted, 1-indexed itemset.
        ground_truth : dict
            Planted pattern stats + dataset-level statistics.
        """
        logger.info(
            "Generating FIM dataset: n=%d, m=%d, avg_l=%.2f, noise=%.0f%%",
            self.n, self.m, self.avg_length, self.noise_ratio * 100,
        )

        # Step 1: power-law item weights
        alpha = float(self.config.get("power_law_alpha", 2.0))
        item_weights = self._generate_power_law_weights(alpha)

        # Step 2: transaction lengths (log-normal)
        lengths = self._generate_lengths()

        # Step 3: assign patterns to transaction indices
        assignments: Dict[int, set] = self._assign_patterns()

        # Step 4: generate transactions
        transactions: List[Transaction] = []
        for t_idx in range(self.n):
            forced = assignments.get(t_idx, set())
            # Transaction must be at least as long as its forced items
            target_len = max(int(lengths[t_idx]), len(forced), 1)
            tx = self._generate_transaction(target_len, forced, item_weights)
            transactions.append(sorted(tx))

        # Step 5: measure and report
        ground_truth = self._build_ground_truth(transactions)

        logger.info(
            "Generation complete. density=%.4f, avg_length=%.2f",
            ground_truth["dataset_stats"]["density"],
            ground_truth["dataset_stats"]["avg_transaction_length"],
        )
        return transactions, ground_truth

    # ─────────────────────────────────────────────────────────────────────────
    # Statistical components
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_power_law_weights(self, alpha: float) -> np.ndarray:
        """
        Produce m item sampling probabilities following a Zipf power law.

        w_r = r^{-alpha}, r = 1..m, then randomly permuted so item IDs
        are not ordered by popularity.

        The resulting empirical support distribution will have a power-law
        exponent ≈ alpha when measured on log-log scale (validated in notebook).
        """
        if not (1.0 <= alpha <= 4.0):
            logger.warning("power_law_alpha=%.2f is outside the typical range [1.5, 3.0].", alpha)

        ranks = np.arange(1, self.m + 1, dtype=float)
        weights = ranks ** (-alpha)
        self.rng.shuffle(weights)          # decouple rank from item ID
        return weights / weights.sum()

    def _generate_lengths(self) -> np.ndarray:
        """
        Sample n transaction lengths from a log-normal distribution.

        Log-normal is intrinsically right-skewed for any sigma > 0.
        sigma=0.6 yields skewness ≈ 2.0, consistent with real retail datasets.
        """
        sigma = float(self.config.get("length_sigma", 0.6))
        mu = _lognormal_mu(self.avg_length, sigma)
        raw = self.rng.lognormal(mu, sigma, self.n)
        return np.clip(np.round(raw), 1, self.m).astype(int)

    def _assign_patterns(self) -> Dict[int, set]:
        """
        Assign planted itemsets to specific transaction indices.

        Noise transactions (indices [n_eligible, n)) are never assigned patterns.
        Multiple patterns can overlap on the same transaction.

        The number of transactions containing pattern k is exactly:
            count_k = round(target_support_k * n)
        """
        n_eligible = int(self.n * (1.0 - self.noise_ratio))
        eligible = np.arange(n_eligible)
        assignments: Dict[int, set] = {}

        for p in self.ground_truth_cfg:
            itemset = set(int(x) for x in p["itemset"])
            target_support = float(p["target_support"])

            # Validate item IDs
            out_of_range = [x for x in itemset if not (1 <= x <= self.m)]
            if out_of_range:
                raise ValueError(
                    f"Pattern itemset {sorted(itemset)} contains item IDs "
                    f"{out_of_range} outside range [1, {self.m}]."
                )

            count = round(target_support * self.n)
            count = min(count, n_eligible)

            chosen = self.rng.choice(eligible, size=count, replace=False)
            for idx in chosen.tolist():
                assignments.setdefault(idx, set()).update(itemset)

        return assignments

    def _generate_transaction(
        self,
        target_length: int,
        forced_items: set,
        base_weights: np.ndarray,
    ) -> set:
        """
        Generate one transaction by affinity-biased weighted sampling.

        Algorithm
        ---------
        1. Start with forced_items (planted pattern items).
        2. Build weight vector = base_weights, boosted by co-occurrence affinities
           from already-selected items (multiplicative, capped at AFFINITY_BOOST_CAP).
        3. Zero out already-selected items.
        4. Sample remaining slots without replacement.
        """
        items = set(forced_items)
        remaining = target_length - len(items)

        if remaining <= 0:
            return items

        # Build affinity-boosted weights
        weights = base_weights.copy()

        for selected in items:
            for neighbor, aff_w in self.affinity.get(selected, {}).items():
                idx = neighbor - 1
                # Multiplicative boost, capped to avoid domination
                weights[idx] = min(
                    weights[idx] * (1.0 + aff_w),
                    base_weights[idx] * self.AFFINITY_BOOST_CAP,
                )

        # Exclude already-selected items
        for it in items:
            weights[it - 1] = 0.0

        total = weights.sum()
        if total < 1e-15:
            return items  # degenerate: all items already selected

        probs = weights / total
        n_available = self.m - len(items)
        n_to_draw = min(remaining, n_available)

        if n_to_draw <= 0:
            return items

        all_ids = np.arange(1, self.m + 1)
        sampled = self.rng.choice(all_ids, size=n_to_draw, replace=False, p=probs)
        items.update(int(x) for x in sampled)

        return items

    # ─────────────────────────────────────────────────────────────────────────
    # Ground-truth measurement
    # ─────────────────────────────────────────────────────────────────────────

    def _build_ground_truth(self, transactions: List[Transaction]) -> Dict:
        """
        Measure actual supports of all planted patterns and dataset-level stats.
        """
        n = len(transactions)
        tx_sets = [frozenset(tx) for tx in transactions]

        planted = []
        for p in self.ground_truth_cfg:
            itemset = frozenset(int(x) for x in p["itemset"])
            target_sup = float(p["target_support"])
            count = sum(1 for tx in tx_sets if itemset <= tx)
            measured_sup = count / n if n > 0 else 0.0
            error = abs(measured_sup - target_sup)

            status = "OK" if error < 0.05 else "WARNING"
            logger.info(
                "[%s] Pattern %s  target=%.3f  measured=%.3f  error=%.3f",
                status, sorted(itemset), target_sup, measured_sup, error,
            )
            planted.append({
                "itemset": sorted(itemset),
                "target_support": target_sup,
                "measured_support": round(measured_sup, 4),
                "transaction_count": count,
                "support_error": round(error, 4),
                "within_tolerance": error < 0.05,
            })

        lengths = [len(tx) for tx in transactions]
        density = sum(lengths) / (n * self.m) if n > 0 and self.m > 0 else 0.0

        return {
            "planted_patterns": planted,
            "dataset_stats": {
                "num_transactions": n,
                "num_items": self.m,
                "avg_transaction_length": round(float(np.mean(lengths)), 4),
                "density": round(density, 6),
                "power_law_alpha": self.config.get("power_law_alpha", 2.0),
                "noise_ratio": self.noise_ratio,
            },
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Output
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def save_spmf(transactions: List[Transaction], path: Path) -> None:
        """
        Write the dataset in SPMF format:
          one transaction per line, items space-separated.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for tx in transactions:
                f.write(" ".join(str(i) for i in tx) + "\n")
        logger.info("SPMF dataset saved → %s  (%d transactions)", path, len(transactions))

    def save_ground_truth(self, ground_truth: Dict, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ground_truth": ground_truth,
            "catalog": {str(k): v for k, v in sorted(self.catalog.items())},
            "affinity": {                                          # ← add this
                str(k): {str(kk): vv for kk, vv in v.items()}
                for k, v in self.affinity.items()
            },
            "config_snapshot": self.config,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("Ground-truth saved → %s", path)
