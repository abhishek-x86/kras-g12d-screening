from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.selectivity import SelectivityConfig, score_selectivity
from src.tier0_filters import Tier0Config, Tier0Filter


@dataclass
class CovalentGeometryConfig:
    max_reactive_distance_a: float = 3.5  # Angstrom cutoff for warhead-to-nucleophile
    required: bool = True


@dataclass
class RlRewardWeights:
    tier0: float = 0.40
    selectivity: float = 0.40
    covalent_geometry: float = 0.20


class UniversalRlScorer:
    """Closed-loop RL scorer logging both successes and failures."""

    def __init__(
        self,
        tier0_cfg: Tier0Config | None = None,
        sel_cfg: SelectivityConfig | None = None,
        cov_cfg: CovalentGeometryConfig | None = None,
        weights: RlRewardWeights | None = None,
        log_path: str | Path = "runs/run2_universal/rl_feedback.jsonl",
    ):
        self.tier0 = Tier0Filter(tier0_cfg)
        self.sel_cfg = sel_cfg or SelectivityConfig()
        self.cov_cfg = cov_cfg or CovalentGeometryConfig()
        self.weights = weights or RlRewardWeights()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _score_covalent_distance(self, reactive_dist_a: float | None) -> tuple[float, bool, list[str]]:
        if reactive_dist_a is None:
            if self.cov_cfg.required:
                return 0.0, False, ["missing_covalent_distance"]
            return 0.5, True, []

        cutoff = self.cov_cfg.max_reactive_distance_a
        if reactive_dist_a <= cutoff:
            return 1.0, True, []

        # Smooth decay past the cutoff up to cutoff + 3.0 A
        decay = max(0.0, 1.0 - (reactive_dist_a - cutoff) / 3.0)
        return round(decay, 4), False, [f"covalent_dist_too_far:{reactive_dist_a:.2f}A"]

    def score_candidate(
        self,
        smiles: str,
        mutant_affinity: float | None = None,
        wt_affinity: float | None = None,
        reactive_dist_a: float | None = None,
        pocket_id: str = "switch_ii_asp12",
        update_seen: bool = True,
        log_result: bool = True,
    ) -> dict[str, Any]:
        t0 = self.tier0.score_one(smiles, update_seen=update_seen)
        sel = score_selectivity(mutant_affinity, wt_affinity, self.sel_cfg)
        cov_reward, cov_passed, cov_reasons = self._score_covalent_distance(reactive_dist_a)

        # Gate downstream score slightly if Tier 0 fails sanitization/kekulization
        if t0.canonical_smiles is None:
            total_reward = round(t0.reward * 0.1, 4)
        else:
            total_reward = round(
                self.weights.tier0 * t0.reward
                + self.weights.selectivity * sel.reward
                + self.weights.covalent_geometry * cov_reward,
                4,
            )

        all_reasons = list(t0.reasons) + list(sel.reasons) + cov_reasons
        record = {
            "smiles": smiles,
            "canonical_smiles": t0.canonical_smiles,
            "pocket_id": pocket_id,
            "total_reward": total_reward,
            "passed_all": t0.passed and sel.passed_affinity and sel.passed_selectivity and cov_passed,
            "tier0": t0.to_dict(),
            "selectivity": asdict(sel),
            "covalent_geometry": {
                "distance_a": reactive_dist_a,
                "passed": cov_passed,
                "reward": cov_reward,
                "reasons": cov_reasons,
            },
            "reasons": all_reasons,
        }

        if log_result:
            with self.log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

        return record
