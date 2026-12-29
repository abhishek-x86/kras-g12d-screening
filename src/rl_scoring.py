from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.selectivity import SelectivityConfig, score_selectivity
from src.tier0_filters import Tier0Config, Tier0Filter


@dataclass
class StateTrapConfig:
    """Deactivated (GDP-OFF) vs. active (GTP-ON) state preference."""
    min_state_delta_kcal_mol: float = 0.5   # Target: GDP affinity at least 0.5 kcal/mol better than GTP
    max_state_delta_kcal_mol: float = 2.5   # Full reward at >= 2.5 kcal/mol OFF-state bias
    required: bool = False


@dataclass
class CovalentGeometryConfig:
    max_reactive_distance_a: float = 3.5
    required: bool = True
    covalent_pockets: tuple[str, ...] = ("switch_ii_asp12",)


@dataclass
class StrainConfig:
    max_strain_kcal_mol: float = 5.0
    zero_reward_kcal_mol: float = 15.0
    required: bool = False


@dataclass
class PoseAwarenessConfig:
    """3D pose quality beyond raw Vina score."""
    max_rmsd_spread_a: float = 2.0
    zero_rmsd_spread_a: float = 5.0
    ifp_weight: float = 0.65
    stability_weight: float = 0.35


@dataclass
class UniquenessConfig:
    enabled: bool = True
    soft_sim_threshold: float = 0.60
    hard_sim_threshold: float = 0.85
    hard_clone_multiplier: float = 0.10


@dataclass
class RlRewardWeights:
    # Pruned tier0 down slightly to make room for state-trap & 3D pose awareness
    tier0: float = 0.12
    selectivity: float = 0.35
    state_trap: float = 0.18
    covalent_geometry: float = 0.20
    pose_quality: float = 0.15


class UniversalRlScorer:
    """Closed-loop RL scorer with deactivated-state-first & 3D pose feedback."""

    def __init__(
        self,
        tier0_cfg: Tier0Config | None = None,
        sel_cfg: SelectivityConfig | None = None,
        state_cfg: StateTrapConfig | None = None,
        cov_cfg: CovalentGeometryConfig | None = None,
        strain_cfg: StrainConfig | None = None,
        pose_cfg: PoseAwarenessConfig | None = None,
        uniqueness_cfg: UniquenessConfig | None = None,
        weights: RlRewardWeights | None = None,
        log_path: str | Path = "runs/run2_universal/rl_feedback.jsonl",
    ):
        self.tier0 = Tier0Filter(tier0_cfg)
        self.sel_cfg = sel_cfg or SelectivityConfig()
        self.state_cfg = state_cfg or StateTrapConfig()
        self.cov_cfg = cov_cfg or CovalentGeometryConfig()
        self.strain_cfg = strain_cfg or StrainConfig()
        self.pose_cfg = pose_cfg or PoseAwarenessConfig()
        self.uniq_cfg = uniqueness_cfg or UniquenessConfig()
        self.weights = weights or RlRewardWeights()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _score_state_trap(
        self,
        gdp_inactive_affinity: float | None,
        gtp_active_affinity: float | None,
    ) -> tuple[float, bool, float | None, list[str]]:
        """Positive delta = prefers deactivated GDP-bound OFF state over GTP-active ON state."""
        if gdp_inactive_affinity is None or gtp_active_affinity is None:
            if self.state_cfg.required:
                return 0.0, False, None, ["missing_state_pair_affinity"]
            return 0.5, True, None, []

        # Since more negative kcal/mol = stronger binding:
        state_delta = round(gtp_active_affinity - gdp_inactive_affinity, 4)
        if state_delta <= 0.0:
            return 0.0, False, state_delta, [f"prefers_active_gtp_state:{state_delta:+.2f}kcal"]

        if state_delta >= self.state_cfg.max_state_delta_kcal_mol:
            return 1.0, True, state_delta, []

        span = max(0.1, self.state_cfg.max_state_delta_kcal_mol)
        reward = round(min(1.0, state_delta / span), 4)
        passed = state_delta >= self.state_cfg.min_state_delta_kcal_mol
        reasons = [] if passed else [f"weak_off_state_bias:{state_delta:+.2f}kcal"]
        return reward, passed, state_delta, reasons

    def _score_covalent_distance(
        self,
        reactive_dist_a: float | None,
        pocket_id: str,
    ) -> tuple[float, bool, list[str]]:
        # Non-covalent allosteric pockets should NOT be penalized for lacking an Asp12 warhead distance
        if pocket_id not in self.cov_cfg.covalent_pockets:
            return 1.0, True, []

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

    def _score_pose_quality(
        self,
        strain_kcal_mol: float | None,
        ifp_score: float | None,
        pose_rmsd_spread_a: float | None,
    ) -> tuple[float, bool, dict[str, Any], list[str]]:
        strain_reward, strain_passed, strain_reasons = self._score_strain(strain_kcal_mol)
        reasons = list(strain_reasons)

        if pose_rmsd_spread_a is None:
            stab_reward = 0.5
        elif pose_rmsd_spread_a <= self.pose_cfg.max_rmsd_spread_a:
            stab_reward = 1.0
        else:
            span = max(0.1, self.pose_cfg.zero_rmsd_spread_a - self.pose_cfg.max_rmsd_spread_a)
            stab_reward = round(max(0.0, 1.0 - (pose_rmsd_spread_a - self.pose_cfg.max_rmsd_spread_a) / span), 4)
            reasons.append(f"unstable_pose_spread:{pose_rmsd_spread_a:.2f}A")

        if ifp_score is None:
            ifp_norm = 0.5
        else:
            ifp_norm = round(max(0.0, min(1.0, float(ifp_score))), 4)

        geom_stability = 0.5 * strain_reward + 0.5 * stab_reward
        pose_reward = round(
            self.pose_cfg.ifp_weight * ifp_norm + self.pose_cfg.stability_weight * geom_stability,
            4,
        )
        details = {
            "strain_kcal_mol": strain_kcal_mol,
            "strain_reward": strain_reward,
            "strain_passed": strain_passed,
            "ifp_score": ifp_score,
            "pose_rmsd_spread_a": pose_rmsd_spread_a,
            "stability_reward": stab_reward,
            "reward": pose_reward,
        }
        return pose_reward, strain_passed, details, reasons

    def _score_uniqueness(self, max_sim_seen: float) -> tuple[float, bool, list[str]]:
        if not self.uniq_cfg.enabled or max_sim_seen <= self.uniq_cfg.soft_sim_threshold:
            return 1.0, True, []

        if max_sim_seen >= self.uniq_cfg.hard_sim_threshold:
            return self.uniq_cfg.hard_clone_multiplier, False, [f"too_similar_clone:{max_sim_seen:.2f}"]

        span = max(0.01, self.uniq_cfg.hard_sim_threshold - self.uniq_cfg.soft_sim_threshold)
        frac = (max_sim_seen - self.uniq_cfg.soft_sim_threshold) / span
        mult = round(
            max(self.uniq_cfg.hard_clone_multiplier, 1.0 - frac * (1.0 - self.uniq_cfg.hard_clone_multiplier)),
            4,
        )
        return mult, True, [f"similarity_penalty:{max_sim_seen:.2f}"]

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
        # New optional deactivated-state-first & 3D pose inputs:
        gtp_active_affinity: float | None = None,
        ifp_score: float | None = None,
        pose_rmsd_spread_a: float | None = None,
    ) -> dict[str, Any]:
        t0 = self.tier0.score_one(smiles, update_seen=update_seen)
        sel = score_selectivity(mutant_affinity, wt_affinity, self.sel_cfg)
        state_reward, state_passed, state_delta, state_reasons = self._score_state_trap(
            gdp_inactive_affinity=mutant_affinity,
            gtp_active_affinity=gtp_active_affinity,
        )
        cov_reward, cov_passed, cov_reasons = self._score_covalent_distance(reactive_dist_a, pocket_id)
        pose_reward, strain_passed, pose_details, pose_reasons = self._score_pose_quality(
            strain_kcal_mol=strain_kcal_mol,
            ifp_score=ifp_score,
            pose_rmsd_spread_a=pose_rmsd_spread_a,
        )
        uniq_mult, uniq_passed, uniq_reasons = self._score_uniqueness(float(t0.max_sim_seen))

        extra_alerts = extra_liability_alerts or []
        extra_reasons = [f"extra_liability:{a}" for a in extra_alerts]

        if t0.canonical_smiles is None or extra_alerts or mutant_affinity is None:
            latch_factor = 0.0
            total_reward = round(t0.reward * 0.05, 4)
        else:
            if sel.delta_kcal_mol is None or sel.delta_kcal_mol <= 0.0:
                latch_factor = 0.0
            else:
                margin = max(0.1, self.sel_cfg.min_delta_kcal_mol)
                latch_factor = min(1.0, sel.delta_kcal_mol / margin)

            missing_warhead = "missing_covalent_warhead" in t0.reasons
            effective_cov_reward = 0.0 if missing_warhead else cov_reward

            raw_reward = (
                self.weights.tier0 * t0.reward
                + self.weights.selectivity * sel.reward
                + self.weights.state_trap * state_reward
                + self.weights.covalent_geometry * (effective_cov_reward * latch_factor)
                + self.weights.pose_quality * pose_reward
            )
            if sel.delta_kcal_mol is not None and sel.delta_kcal_mol <= 0.0:
                raw_reward *= 0.25

            # Keep covalent clearly preferred while allowing sparing strong non-covalent binders
            if missing_warhead:
                raw_reward *= 0.45

            total_reward = round(raw_reward * uniq_mult, 4)

        all_reasons = (
            list(t0.reasons)
            + list(sel.reasons)
            + state_reasons
            + cov_reasons
            + pose_reasons
            + uniq_reasons
            + extra_reasons
        )
        record = {
            "smiles": smiles,
            "canonical_smiles": t0.canonical_smiles,
            "pocket_id": pocket_id,
            "total_reward": total_reward,
            "latch_factor": round(latch_factor, 4),
            "passed_all": (
                t0.passed
                and not extra_alerts
                and sel.passed_affinity
                and sel.passed_selectivity
                and state_passed
                and cov_passed
                and strain_passed
                and uniq_passed
            ),
            "tier0": t0.to_dict(),
            "selectivity": asdict(sel),
            "state_trap": {
                "gdp_inactive_affinity": mutant_affinity,
                "gtp_active_affinity": gtp_active_affinity,
                "state_delta_kcal_mol": state_delta,
                "passed": state_passed,
                "reward": state_reward,
                "reasons": state_reasons,
            },
            "covalent_geometry": {
                "distance_a": reactive_dist_a,
                "passed": cov_passed,
                "reward": cov_reward,
                "reasons": cov_reasons,
            },
            "pose_quality": pose_details,
            "uniqueness": {
                "max_sim_seen": t0.max_sim_seen,
                "multiplier": uniq_mult,
                "passed": uniq_passed,
                "reasons": uniq_reasons,
            },
            "extra_liability_alerts": extra_alerts,
            "reasons": all_reasons,
        }

        if log_result:
            with self.log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

        return record
