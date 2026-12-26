from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SelectivityConfig:
    mutant_receptor: str = "receptors/7RT1_fixed_receptor.pdbqt"
    wt_receptor: str = "receptors/7RT1_wt_gly12.pdbqt"
    max_mutant_affinity: float = -8.5   # kcal/mol (more negative = stronger)
    min_delta_kcal_mol: float = 1.5     # WT - Mutant >= 1.5 favors mutant
    reward_scale_kcal: float = 3.0      # Delta where selectivity reward hits 1.0

    def validate_paths(self) -> None:
        for path_str in (self.mutant_receptor, self.wt_receptor):
            if not Path(path_str).exists():
                raise FileNotFoundError(f"Receptor not found: {path_str}")


@dataclass
class SelectivityResult:
    mutant_affinity: float | None
    wt_affinity: float | None
    delta_kcal_mol: float | None
    passed_affinity: bool
    passed_selectivity: bool
    reward: float
    reasons: list[str]


def score_selectivity(
    mutant_affinity: float | None,
    wt_affinity: float | None,
    config: SelectivityConfig | None = None,
) -> SelectivityResult:
    """Score mutant-over-WT selectivity where delta = WT - mutant (kcal/mol)."""
    cfg = config or SelectivityConfig()
    reasons: list[str] = []

    if mutant_affinity is None or wt_affinity is None:
        return SelectivityResult(
            mutant_affinity=mutant_affinity,
            wt_affinity=wt_affinity,
            delta_kcal_mol=None,
            passed_affinity=False,
            passed_selectivity=False,
            reward=0.0,
            reasons=["missing_docking_affinity"],
        )

    delta = round(float(wt_affinity) - float(mutant_affinity), 3)
    passed_aff = mutant_affinity <= cfg.max_mutant_affinity
    passed_sel = delta >= cfg.min_delta_kcal_mol

    if not passed_aff:
        reasons.append(f"weak_mutant_affinity:{mutant_affinity:.2f}")
    if not passed_sel:
        reasons.append(f"low_wt_selectivity:{delta:.2f}")

    # Smooth reward in [0, 1]
    aff_norm = max(0.0, min(1.0, (-mutant_affinity - 5.0) / max(-cfg.max_mutant_affinity - 5.0, 1e-6)))
    sel_norm = max(0.0, min(1.0, delta / max(cfg.reward_scale_kcal, 1e-6)))
    reward = round(0.5 * aff_norm + 0.5 * sel_norm, 4)

    return SelectivityResult(
        mutant_affinity=round(float(mutant_affinity), 3),
        wt_affinity=round(float(wt_affinity), 3),
        delta_kcal_mol=delta,
        passed_affinity=passed_aff,
        passed_selectivity=passed_sel,
        reward=reward,
        reasons=reasons,
    )
