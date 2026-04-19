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
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple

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

        self.avg_length: float = self._resolve_avg_length()
        self.ground_truth_cfg: List[Dict] = self._generate_ground_truth_patterns()

    # ── Config resolution ────────────────────────────────────────────────────

    def _resolve_avg_length(self) -> float:
        """
        Read avg_length from config. Density is derived via avg_length / num_items
        (spec §3.1.1), so density is never a config input.
        """
        if "avg_length" not in self.config:
            raise ValueError("Config must specify 'avg_length'.")
        return float(np.clip(self.config["avg_length"], 1.0, self.m))

    def _generate_ground_truth_patterns(self) -> List[Dict]:
        """
        Programmatically generate planted pattern definitions.

        Config fields
        -------------
        num_planted_patterns : int
            Number of patterns to generate (P).
        pattern_size_range : [int, int], optional
            Min/max items per pattern. Default: [2, min(5, avg_length)].
        support_range : [float, float], optional
            Min/max target support. Default: [0.05, 0.30].
        overlap : float, optional
            Fraction of items reused from the shared pool across patterns
            (0.0 = fully disjoint, 1.0 = maximum overlap). Default: 0.0.

        Constraints respected
        ---------------------
        - Item IDs in [1, m].
        - Pattern size ≤ floor(avg_length) so patterns don't dominate transactions.
        - Total distinct pattern items ≤ m (cannot plant more items than exist).
        - Each pattern's target support ≤ (1 - noise_ratio) since noise
          transactions never receive planted patterns.
        """
        p_count = int(self.config.get("num_planted_patterns", 0))
        if p_count <= 0:
            return []

        max_pattern_size = max(2, int(self.avg_length))
        default_size_range = [2, min(5, max_pattern_size)]
        size_range = self.config.get("pattern_size_range", default_size_range)
        size_lo = max(2, int(size_range[0]))
        size_hi = min(int(size_range[1]), max_pattern_size)
        if size_lo > size_hi:
            size_lo = size_hi

        max_support = round(1.0 - self.noise_ratio, 2)
        default_support_range = [0.05, min(0.30, max_support)]
        support_range = self.config.get("support_range", default_support_range)
        sup_lo = max(0.01, float(support_range[0]))
        sup_hi = min(float(support_range[1]), max_support)
        if sup_lo > sup_hi:
            sup_lo = sup_hi

        overlap = float(self.config.get("overlap", 0.0))
        overlap = max(0.0, min(1.0, overlap))

        # ── Capacity budget ─────────────────────────────────────────────────
        # Reserve at most 50% of total transaction capacity for planted patterns
        # so background items still dominate and distributions stay realistic.
        n_eligible = int(self.n * (1.0 - self.noise_ratio))
        total_capacity = n_eligible * self.avg_length
        pattern_budget = total_capacity * 0.5

        avg_size = (size_lo + size_hi) / 2.0
        avg_sup = (sup_lo + sup_hi) / 2.0
        estimated_cost = p_count * avg_size * avg_sup * self.n

        if estimated_cost > pattern_budget:
            # Scale down supports proportionally to fit within budget
            scale = pattern_budget / estimated_cost
            sup_hi = round(sup_hi * scale, 3)
            sup_lo = round(min(sup_lo, sup_hi), 3)
            sup_lo = max(0.01, sup_lo)
            logger.info(
                "Capacity budget: P=%d would need %.0f slots but budget is %.0f. "
                "Auto-scaled support range to [%.3f, %.3f].",
                p_count, estimated_cost, pattern_budget, sup_lo, sup_hi,
            )

        # Build a shared pool: items that can be reused across patterns
        all_ids = list(range(1, self.m + 1))
        self.rng.shuffle(all_ids)

        shared_pool_size = max(1, int(self.m * 0.1))  # 10% of items
        shared_pool = all_ids[:shared_pool_size]
        private_pool = list(all_ids[shared_pool_size:])
        private_idx = 0

        patterns: List[Dict] = []
        used_itemsets: set = set()  # track frozen sets to avoid duplicates

        for _ in range(p_count):
            size = int(self.rng.integers(size_lo, size_hi + 1))

            # Determine how many items come from the shared pool
            n_shared = int(round(size * overlap))
            n_shared = min(n_shared, len(shared_pool), size - 1)  # at least 1 private
            n_private = size - n_shared

            # Pick shared items
            if n_shared > 0:
                shared_pick = self.rng.choice(
                    shared_pool, size=n_shared, replace=False
                ).tolist()
            else:
                shared_pick = []

            # Pick private items (no reuse)
            private_pick = []
            while len(private_pick) < n_private and private_idx < len(private_pool):
                private_pick.append(private_pool[private_idx])
                private_idx += 1

            # Fallback: if private pool exhausted, draw from full range
            if len(private_pick) < n_private:
                remaining = [
                    i for i in range(1, self.m + 1)
                    if i not in set(shared_pick) and i not in set(private_pick)
                ]
                need = n_private - len(private_pick)
                if remaining and need > 0:
                    extra = self.rng.choice(
                        remaining, size=min(need, len(remaining)), replace=False
                    ).tolist()
                    private_pick.extend(extra)

            itemset = sorted(set(shared_pick + private_pick))

            # Avoid duplicate itemsets
            key = frozenset(itemset)
            if key in used_itemsets:
                continue
            used_itemsets.add(key)

            # Random support within range
            target_support = round(
                float(self.rng.uniform(sup_lo, sup_hi)), 2
            )

            patterns.append({
                "itemset": itemset,
                "target_support": target_support,
            })

        logger.info(
            "Generated %d planted patterns (size %d–%d, support %.2f–%.2f, overlap=%.2f)",
            len(patterns), size_lo, size_hi, sup_lo, sup_hi, overlap,
        )
        return patterns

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
        if "power_law_alpha" not in self.config:
            raise ValueError("Config must specify 'power_law_alpha'.")
        alpha = float(self.config["power_law_alpha"])
        item_weights = self._generate_power_law_weights(alpha)

        # Step 2: transaction lengths (log-normal)
        lengths = self._generate_lengths()

        # Step 3: assign patterns to transaction indices (length-aware)
        assignments: Dict[int, set] = self._assign_patterns(lengths)

        # Step 4: generate transactions
        transactions: List[Transaction] = []
        for t_idx in range(self.n):
            forced = assignments.get(t_idx, set())
            # Transaction length is the max of sampled length and forced items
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
        if "length_sigma" not in self.config:
            raise ValueError("Config must specify 'length_sigma'.")
        sigma = float(self.config["length_sigma"])
        mu = _lognormal_mu(self.avg_length, sigma)
        raw = self.rng.lognormal(mu, sigma, self.n)
        return np.clip(np.round(raw), 1, self.m).astype(int)

    def _assign_patterns(self, lengths: np.ndarray) -> Dict[int, set]:
        """
        Assign planted itemsets to specific transaction indices.

        Length-aware: a pattern is only assigned to a transaction if the
        forced items (existing + new) would not exceed that transaction's
        sampled length. This prevents combinatorial explosion when P is large.

        Noise transactions (indices [n_eligible, n)) are never assigned patterns.
        Patterns are assigned in random order to avoid bias toward early patterns.

        The number of transactions containing pattern k is:
            count_k = round(target_support_k * n)
        but may be slightly lower if capacity is exhausted.
        """
        n_eligible = int(self.n * (1.0 - self.noise_ratio))
        assignments: Dict[int, set] = {}
        # Track forced item count per transaction for capacity checks
        forced_size: Dict[int, int] = {}

        # Shuffle pattern order to avoid systematic bias
        pattern_order = list(range(len(self.ground_truth_cfg)))
        self.rng.shuffle(pattern_order)

        for p_idx in pattern_order:
            p = self.ground_truth_cfg[p_idx]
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

            # Build candidate list: eligible transactions where this pattern fits
            eligible_indices = []
            for idx in range(n_eligible):
                current_forced = forced_size.get(idx, 0)
                # New items this pattern would add (not already forced)
                existing = assignments.get(idx, set())
                new_items = len(itemset - existing)
                total_after = current_forced + new_items
                if total_after <= int(lengths[idx]):
                    eligible_indices.append(idx)

            eligible_arr = np.array(eligible_indices)
            actual_count = min(count, len(eligible_arr))

            if actual_count < count:
                logger.warning(
                    "Pattern %s: only %d/%d transactions have capacity "
                    "(target_support=%.2f). Actual support will be %.3f.",
                    sorted(itemset), actual_count, count,
                    target_support, actual_count / self.n,
                )

            if actual_count <= 0:
                logger.warning(
                    "Pattern %s: no eligible transactions — skipping.",
                    sorted(itemset),
                )
                continue

            chosen = self.rng.choice(eligible_arr, size=actual_count, replace=False)
            for idx in chosen.tolist():
                existing = assignments.get(idx, set())
                new_items = itemset - existing
                assignments.setdefault(idx, set()).update(itemset)
                forced_size[idx] = forced_size.get(idx, 0) + len(new_items)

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
            "affinity": {
                str(k): {str(kk): vv for kk, vv in v.items()}
                for k, v in self.affinity.items()
            },
            "config_snapshot": self.config,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("Ground-truth saved → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# HUIMGenerator
# ─────────────────────────────────────────────────────────────────────────────

class HUIMGenerator(FIMGenerator):
    """
    Extends FIMGenerator to produce HUIM datasets.

    Additions over FIMGenerator
    ---------------------------
    - External utility (profit) table: p(i) per item.
    - Internal utilities per transaction: IU(i,t) = q(i,t) * p(i).
    - Transaction utility: TU(t) = sum of IU(i,t) for all items in t.
    - Planted patterns partitioned into frequent-HUIs and rare-HUIs via decouple_ratio.
    - SPMF HUI-Miner output: 'items:TU:IU1 IU2 ...' (IU values pre-multiplied by p(i)).

    Config fields (under "huim" sub-key)
    -------------------------------------
    profit_distribution  : "power_law" | "uniform"
    profit_range         : [lo, hi]
    quantity_distribution: "uniform" | "geometric"
    quantity_range       : [lo, hi]
    min_utility_threshold: float   (delta — minimum utility for a HUI)
    decouple_ratio       : float   (fraction of planted HUIs that are rare, ∈ [0, 1])
    support_threshold    : float   (theta — support boundary for decoupling table)
    """

    def __init__(
        self,
        config: Dict,
        catalog: Catalog,
        affinity: AffinityMatrix,
    ) -> None:
        huim_cfg = config.get("huim", {})
        pr = huim_cfg.get("profit_range", [1, 100])
        qr = huim_cfg.get("quantity_range", [1, 5])
        self._profit_range: Tuple[int, int] = (int(pr[0]), int(pr[1]))
        self._profit_dist: str = huim_cfg.get("profit_distribution", "power_law")
        self._qty_range: Tuple[int, int] = (int(qr[0]), int(qr[1]))
        self._qty_dist: str = huim_cfg.get("quantity_distribution", "uniform")
        # 0 means "auto-calibrate" — see _calibrate_delta().
        self._delta: float = float(huim_cfg.get("min_utility_threshold", 0))
        self._decouple_ratio: float = float(huim_cfg.get("decouple_ratio", 0.0))
        self._theta: float = float(huim_cfg.get("support_threshold", 0.10))
        if "profit_power_law_exponent" not in huim_cfg:
            raise ValueError("HUIM config must specify 'profit_power_law_exponent'.")
        self._profit_pl_exp: float = float(huim_cfg["profit_power_law_exponent"])

        # Build profit table before super().__init__() so it is available when
        # _generate_ground_truth_patterns() is called from within super().__init__().
        profit_rng = np.random.default_rng(config.get("seed", None))
        self.profits: Dict[int, int] = self._build_profit_table(
            profit_rng, int(config["num_items"])
        )

        super().__init__(config, catalog, affinity)

        # Delta calibration hint (skip when auto-calibration is requested)
        if self._delta > 0:
            avg_qty = (self._qty_range[0] + self._qty_range[1]) / 2.0
            avg_profit = sum(self.profits.values()) / len(self.profits)
            estimated_rare_utility = self._theta * 0.4 * self.n * 2.5 * avg_qty * avg_profit
            if self._delta > estimated_rare_utility * 3:
                logger.warning(
                    "min_utility_threshold=%.0f may be too high for rare-HUI patterns. "
                    "Estimated rare-HUI utility ≈ %.0f. Consider delta ≤ %.0f.",
                    self._delta, estimated_rare_utility, estimated_rare_utility,
                )

    # ── Profit table ─────────────────────────────────────────────────────────

    def _build_profit_table(self, rng: np.random.Generator, m: int) -> Dict[int, int]:
        """Sample external utility (profit) for each of the m items."""
        lo, hi = self._profit_range
        if self._profit_dist == "power_law":
            ranks = np.arange(1, m + 1, dtype=float)
            raw = ranks ** (-self._profit_pl_exp)
            raw_min, raw_max = raw[-1], raw[0]
            profits = np.round(
                lo + (hi - lo) * (raw - raw_min) / (raw_max - raw_min)
            ).astype(int)
            rng.shuffle(profits)  # decouple profit rank from item ID
        else:  # uniform
            profits = rng.integers(lo, hi + 1, size=m)
        return {i + 1: int(profits[i]) for i in range(m)}

    # ── Pattern generation override ──────────────────────────────────────────

    def _generate_ground_truth_patterns(self) -> List[Dict]:
        """
        Partition planted patterns into frequent-HUIs and rare-HUIs.

        Patterns whose items have the highest combined profit are assigned as
        rare-HUIs (target_support < theta) so that they can still reach delta
        despite appearing in few transactions.
        """
        patterns = super()._generate_ground_truth_patterns()
        if not patterns:
            return patterns

        n_rare = round(len(patterns) * self._decouple_ratio)
        if n_rare <= 0:
            for p in patterns:
                p["pattern_type"] = "frequent_hui"
            return patterns

        # Highest-profit itemsets → rare-HUI (they can accumulate enough utility even rarely)
        patterns.sort(
            key=lambda p: sum(self.profits.get(i, 0) for i in p["itemset"]),
            reverse=True,
        )

        max_support = round(1.0 - self.noise_ratio, 2)
        for i, p in enumerate(patterns):
            if i < n_rare:
                p["target_support"] = round(
                    float(self.rng.uniform(0.01, max(0.011, self._theta * 0.8))), 3
                )
                p["pattern_type"] = "rare_hui"
            else:
                if p["target_support"] < self._theta:
                    p["target_support"] = round(
                        float(self.rng.uniform(
                            self._theta, min(self._theta * 2.0, max_support)
                        )), 3
                    )
                p["pattern_type"] = "frequent_hui"

        logger.info(
            "HUIM pattern split: %d frequent-HUI, %d rare-HUI "
            "(decouple_ratio=%.2f, theta=%.2f)",
            len(patterns) - n_rare, n_rare, self._decouple_ratio, self._theta,
        )
        return patterns

    # ── Public entry point ────────────────────────────────────────────────────

    def generate(self) -> Tuple[List, Dict]:
        """
        Generate HUIM dataset.

        Returns
        -------
        huim_transactions : list of (items, TU, item_utils)
            items      : sorted list of item IDs
            TU         : transaction utility = sum(IU(i,t) for i in items)
            item_utils : IU(i,t) = q(i,t) * p(i), same order as items
        ground_truth : dict
        """
        transactions, fim_gt = super().generate()
        huim_txs = self._attach_utilities(transactions)
        ground_truth = self._build_huim_ground_truth(huim_txs, fim_gt)
        return huim_txs, ground_truth

    def _attach_utilities(self, transactions: List[Transaction]) -> List[Tuple]:
        """Compute IU(i,t) = q(i,t)*p(i) and TU for every transaction."""
        lo, hi = self._qty_range
        result = []
        for tx in transactions:
            if self._qty_dist == "geometric":
                mean_q = (lo + hi) / 2.0
                p_geom = min(1.0 / max(mean_q, 1.0), 1.0)
                qtys = np.clip(self.rng.geometric(p_geom, size=len(tx)), lo, hi).tolist()
            else:
                qtys = self.rng.integers(lo, hi + 1, size=len(tx)).tolist()
            item_utils = [int(q) * self.profits[item] for q, item in zip(qtys, tx)]
            result.append((tx, sum(item_utils), item_utils))
        return result

    # ── Ground-truth measurement ──────────────────────────────────────────────

    def _calibrate_delta(
        self,
        rare_utils: List[int],
        freq_utils: List[int],
    ) -> float:
        """
        Auto-adjust delta to maximize min(|cell_B|, |cell_C|).

        Rationale
        ---------
        Cell_B = rare patterns with utility ≥ delta  (support < theta, HUI).
        Cell_C = frequent patterns with utility < delta (support ≥ theta, not HUI).
        The decoupling experiment needs both populated — a sample of size 1 in
        either cell is statistically fragile. Rather than using the midpoint of
        the [min_freq, max_rare] overlap (which is blind to distribution shape),
        we scan every candidate split point and pick the one that balances the
        two cells. Candidates are the rare utilities themselves; B counts rare
        ≥ delta, C counts freq < delta. Tie-breaker: larger |B|+|C|.

        If current delta > 0 already produces both cells non-empty, keep it.
        If no overlap exists (max_rare ≤ min_freq), profit contrast is too
        low — set delta = 0.9 * max_rare so at least one rare pattern is a HUI
        and warn the user to widen profit_range.
        """
        if not rare_utils or not freq_utils:
            return self._delta

        if self._delta > 0:
            b = sum(1 for u in rare_utils if u >= self._delta)
            c = sum(1 for u in freq_utils if u < self._delta)
            if b > 0 and c > 0:
                return self._delta

        max_rare = max(rare_utils)
        min_freq = min(freq_utils)

        if max_rare <= min_freq:
            calibrated = round(max_rare * 0.9)
            logger.warning(
                "Profit contrast too low for proper decoupling "
                "(max rare utility=%.0f ≤ min frequent utility=%.0f). "
                "Increase 'profit_range' to create rarer-but-profitable items.",
                max_rare, min_freq,
            )
        else:
            # Scan: for each candidate delta, compute (|B|, |C|) and pick the
            # split that maximizes min(|B|, |C|), breaking ties on |B|+|C|.
            # Candidates = rare utilities (each is a natural B/C boundary).
            best = None
            for cand in sorted(set(rare_utils)):
                if cand <= min_freq or cand > max_rare:
                    continue
                b = sum(1 for u in rare_utils if u >= cand)
                c = sum(1 for u in freq_utils if u < cand)
                score = (min(b, c), b + c)
                if best is None or score > best[0]:
                    best = (score, cand, b, c)

            if best is None:
                calibrated = round((max_rare + min_freq) / 2)
            else:
                _, calibrated, b, c = best
                logger.info(
                    "Delta scan: chose %.0f → |B|=%d, |C|=%d "
                    "(overlap range [%.0f, %.0f]).",
                    calibrated, b, c, min_freq, max_rare,
                )
                calibrated = round(calibrated)

        logger.warning(
            "Delta auto-calibrated: %.0f → %.0f "
            "(max_rare=%.0f, min_freq=%.0f). "
            "Set 'min_utility_threshold': %.0f in config to suppress this.",
            self._delta, calibrated, max_rare, min_freq, calibrated,
        )
        return float(calibrated)

    def _build_huim_ground_truth(self, huim_txs: List[Tuple], fim_gt: Dict) -> Dict:
        """Extend FIM ground truth with utility measurements and decoupling table."""
        tx_sets = [frozenset(tx) for tx, _, _ in huim_txs]
        # Per-transaction item→IU lookup for fast utility computation
        tx_iu = [
            {item: iu for item, iu in zip(tx, ius)}
            for tx, _, ius in huim_txs
        ]

        # _build_ground_truth (base class) creates new dicts that drop pattern_type.
        # Rebuild the lookup from the original ground_truth_cfg.
        pattern_type_lookup = {
            frozenset(int(i) for i in p["itemset"]): p.get("pattern_type", "frequent_hui")
            for p in self.ground_truth_cfg
        }

        total_db_utility = sum(tu for _, tu, _ in huim_txs)

        # ── Pass 1: measure all utilities ────────────────────────────────────
        raw = []
        for p in fim_gt["planted_patterns"]:
            itemset = frozenset(p["itemset"])
            utility = sum(
                sum(tx_iu[idx][item] for item in itemset)
                for idx, tx_s in enumerate(tx_sets)
                if itemset <= tx_s
            )
            ptype = pattern_type_lookup.get(itemset, "frequent_hui")
            raw.append((p, itemset, utility, ptype))

        # ── Delta calibration ────────────────────────────────────────────────
        rare_utils = [u for _, _, u, t in raw if t == "rare_hui"]
        freq_utils = [u for _, _, u, t in raw if t == "frequent_hui"]
        effective_delta = self._calibrate_delta(rare_utils, freq_utils)

        # ── Pass 2: classify with effective delta ────────────────────────────
        cell_a, cell_b, cell_c, cell_d = [], [], [], []
        planted = []

        for p, itemset, utility, ptype in raw:
            is_hui = utility >= effective_delta
            is_frequent = p["measured_support"] >= self._theta

            entry = {**p, "measured_utility": utility, "is_hui": is_hui, "pattern_type": ptype}
            planted.append(entry)

            if is_frequent and is_hui:
                cell_a.append(p["itemset"])
            elif not is_frequent and is_hui:
                cell_b.append(p["itemset"])
            elif is_frequent and not is_hui:
                cell_c.append(p["itemset"])
            else:
                cell_d.append(p["itemset"])

        if len(cell_b) == 0:
            logger.warning(
                "Decoupling WARNING: cell_B is empty after calibration. "
                "Increase 'profit_range' in config for stronger utility contrast."
            )

        u_values = [tu for _, tu, _ in huim_txs]
        return {
            "planted_patterns": planted,
            "dataset_stats": {
                **fim_gt["dataset_stats"],
                "total_db_utility": total_db_utility,
                "avg_transaction_utility": round(float(np.mean(u_values)), 2),
                "max_transaction_utility": int(max(u_values)) if u_values else 0,
            },
            "decoupling_table": {
                "theta_used": self._theta,
                "delta_configured": self._delta,
                "delta_used": effective_delta,
                "cell_A_count": len(cell_a), "cell_B_count": len(cell_b),
                "cell_C_count": len(cell_c), "cell_D_count": len(cell_d),
                "cell_A": cell_a, "cell_B": cell_b,
                "cell_C": cell_c, "cell_D": cell_d,
            },
        }

    # ── Output ────────────────────────────────────────────────────────────────

    def save_ground_truth(self, ground_truth: Dict, path: Path) -> None:
        """Save HUIM ground truth, including the profit table."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ground_truth": ground_truth,
            "profits": {str(k): v for k, v in sorted(self.profits.items())},
            "catalog": {str(k): v for k, v in sorted(self.catalog.items())},
            "affinity": {
                str(k): {str(kk): vv for kk, vv in v.items()}
                for k, v in self.affinity.items()
            },
            "config_snapshot": self.config,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("HUIM ground-truth saved → %s", path)

    @staticmethod
    def save_spmf_huim(huim_txs: List[Tuple], path: Path) -> None:
        """
        Write SPMF HUI-Miner format: 'item1 item2:TU:IU1 IU2' per line.
        IU(i,t) = q(i,t) * p(i), as required by SPMF HUI-Miner.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for tx, tu, item_utils in huim_txs:
                items_str = " ".join(str(i) for i in tx)
                utils_str = " ".join(str(u) for u in item_utils)
                f.write(f"{items_str}:{tu}:{utils_str}\n")
        logger.info(
            "SPMF HUIM dataset saved → %s  (%d transactions)", path, len(huim_txs)
        )
