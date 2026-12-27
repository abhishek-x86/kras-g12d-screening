from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.selectivity import SelectivityConfig, score_selectivity
from src.tier0_filters import Tier0Config, Tier0Filter


@dataclass
class CovalentGeometryConfig:
    max_reactive_distance_a: float = 3.5
    required: bool = True


@dataclass
class StrainConfig:
    max_strain_kcal_mol: float = 5.0
    zero_reward_kcal_mol: float = 15.0
    required: bool = False


@dataclass
class RlRewardWeights:
    tier0: float = 0.20
    selectivity: float = 0.50
    covalent_geometry: float = 0.20
    strain: float = 0.10


class UniversalRlScorer:
    """Closed-loop RL scorer logging both successes and failures."""

    def __init__(
        self,
        tier0_cfg: Tier0Config | None = None,
        sel_cfg: SelectivityConfig | None = None,
        cov_cfg: CovalentGeometryConfig | None = None,
        strain_cfg: StrainConfig | None = None,
        weights: RlRewardWeights | None = None,
        log_path: str | Path = "runs/run2_universal/rl_feedback.jsonl",
    ):
        self.tier0 = Tier0Filter(tier0_cfg)
        self.sel_cfg = sel_cfg or SelectivityConfig()
        self.cov_cfg = cov_cfg or CovalentGeometryConfig()
        self.strain_cfg = strain_cfg or StrainConfig()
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

        decay = max(0.0, 1.0 - (reactive_dist_a - cutoff) / 3.0)
        return round(decay, 4), False, [f"covalent_dist_too_far:{reactive_dist_a:.2f}A"]

    def _score_strain(self, strain_kcal_mol: float | None) -> tuple[float, bool, list[str]]:
        if strain_kcal_mol is None:
            if self.strain_cfg.required:
                return 0.0, False, ["missing_strain_energy"]
            return 0.5, True, []

        hi = self.strain_cfg.max_strain_kcal_mol
        zero_at = max(hi + 0.1, self.strain_cfg.zero_reward_kcal_mol)
        if strain_kcal_mol <= hi:
            return 1.0, True, []

        decay = max(0.0, 1.0 - (strain_kcal_mol - hi) / (zero_at - hi))
        return round(decay, 4), False, [f"high_3d_strain:{strain_kcal_mol:.2f}kcal"]

    def score_candidate(
        self,
        smiles: str,
        mutant_affinity: float | None = None,
        wt_affinity: float | None = None,
        reactive_dist_a: float | None = None,
        strain_kcal_mol: float | None = None,
        extra_liability_alerts: list[str] | None = None,
        pocket_id: str = "switch_ii_asp12",
        update_seen: bool = True,
        log_result: bool = True,
    ) -> dict[str, Any]:
        t0 = self.tier0.score_one(smiles, update_seen=update_seen)
        sel = score_selectivity(mutant_affinity, wt_affinity, self.sel_cfg)
        cov_reward, cov_passed, cov_reasons = self._score_covalent_distance(reactive_dist_a)
        strain_reward, strain_passed, strain_reasons = self._score_strain(strain_kcal_mol)

        extra_alerts = extra_liability_alerts or []
        extra_reasons = [f"extra_liability:{a}" for a in extra_alerts]

        if t0.canonical_smiles is None or extra_alerts:
            total_reward = round(t0.reward * 0.05, 4)
        else:
            raw_reward = (
                self.weights.tier0 * t0.reward
                + self.weights.selectivity * sel.reward
                + self.weights.covalent_geometry * cov_reward
                + self.weights.strain * strain_reward
            )
            # Crush non-selective binders (WT binds as well as or tighter than mutant)
            if sel.delta_kcal_mol is not None and sel.delta_kcal_mol <= 0.0:
                raw_reward *= 0.25
            total_reward = round(raw_reward, 4)

        all_reasons = list(t0.reasons) + list(sel.reasons) + cov_reasons + strain_reasons + extra_reasons
        record = {
            "smiles": smiles,
            "canonical_smiles": t0.canonical_smiles,
            "pocket_id": pocket_id,
            "total_reward": total_reward,
            "passed_all": (
                t0.passed
                and not extra_alerts
                and sel.passed_affinity
                and sel.passed_selectivity
                and cov_passed
                and strain_passed
            ),
            "tier0": t0.to_dict(),
            "selectivity": asdict(sel),
            "covalent_geometry": {
                "distance_a": reactive_dist_a,
                "passed": cov_passed,
                "reward": cov_reward,
                "reasons": cov_reasons,
            },
            "strain": {
                "strain_kcal_mol": strain_kcal_mol,
                "passed": strain_passed,
                "reward": strain_reward,
                "reasons": strain_reasons,
            },
            "extra_liability_alerts": extra_alerts,
            "reasons": all_reasons,
        }

        if log_result:
            with self.log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

        return record
