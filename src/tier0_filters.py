from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Starter electrophilic warhead SMARTS (tune per target residue in config)
DEFAULT_WARHEAD_SMARTS: dict[str, str] = {
    "acrylamide": "[#6]=[#6]C(=O)N",
    "chloroacetamide": "ClCC(=O)N",
    "vinyl_sulfone": "[#6]=[#6]S(=O)(=O)[#6]",
    "alpha_cyanoacrylamide": "[#6]=[#6](C#N)C(=O)N",
    "propiolamide": "C#CC(=O)N",
    "epoxide": "C1OC1",
}

# Minimal extra liability alerts beyond the intentional warhead
DEFAULT_LIABILITY_SMARTS: dict[str, str] = {
    "nitro_aromatic": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]c",
    "peroxide": "OO",
    "azo": "[#6]N=N[#6]",
    "acyl_halide": "C(=O)[F,Cl,Br,I]",
    "poly_halogenated_aliphatic": "C([F,Cl,Br,I])([F,Cl,Br,I])[F,Cl,Br,I]",
    "thiourea": "NC(=S)N",
}


@dataclass
class Tier0Config:
    min_qed: float = 0.50
    max_mw: float = 650.0
    min_mw: float = 180.0
    max_logp: float = 5.5
    max_tpsa: float = 140.0
    max_hbd: int = 5
    max_hba: int = 10
    max_rot_bonds: int = 12
    require_warhead: bool = True
    max_warhead_matches: int = 1
    max_liability_alerts: int = 0
    max_tanimoto_to_seen: float = 0.85
    warhead_smarts: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_WARHEAD_SMARTS)
    )
    liability_smarts: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LIABILITY_SMARTS)
    )


@dataclass
class Tier0Result:
    smiles: str
    canonical_smiles: str | None
    passed: bool
    reward: float
    kekulized: bool
    qed: float | None
    mw: float | None
    logp: float | None
    tpsa: float | None
    scaffold: str | None
    warheads: list[str] = field(default_factory=list)
    liability_alerts: list[str] = field(default_factory=list)
    max_sim_seen: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config_from_yaml(path: str | Path) -> Tier0Config:
    """Load Tier 0 settings from target YAML if PyYAML is installed."""
    cfg = Tier0Config()
    p = Path(path)
    if not p.exists():
        return cfg

    try:
        import yaml  # type: ignore
    except ImportError:
        return cfg

    raw = yaml.safe_load(p.read_text()) or {}
    thresholds = raw.get("thresholds", {})
    cov = raw.get("covalency", {})

    if "min_qed" in thresholds:
        cfg.min_qed = float(thresholds["min_qed"])
    if "required" in cov:
        cfg.require_warhead = bool(cov["required"])
    if "max_reactive_alerts" in cov:
        cfg.max_warhead_matches = int(cov["max_reactive_alerts"])

    allowed = cov.get("allowed_warheads") or []
    if allowed:
        if isinstance(allowed, dict):
            cfg.warhead_smarts = {str(k): str(v) for k, v in allowed.items()}
        elif isinstance(allowed, list):
            cfg.warhead_smarts = {
                f"warhead_{i}": str(s) for i, s in enumerate(allowed)
            }
    return cfg


class Tier0Filter:
    """Fast chemical, kekulization, warhead, QED, and diversity gate."""

    def __init__(self, config: Tier0Config | None = None):
        self.cfg = config or Tier0Config()
        self._warheads = self._compile_smarts(self.cfg.warhead_smarts)
        self._liabilities = self._compile_smarts(self.cfg.liability_smarts)
        self._seen_fps: list = []

    @staticmethod
    def _compile_smarts(mapping: dict[str, str]) -> dict[str, Chem.Mol]:
        compiled: dict[str, Chem.Mol] = {}
        for name, smarts in mapping.items():
            patt = Chem.MolFromSmarts(smarts)
            if patt is not None:
                compiled[name] = patt
        return compiled

    def _try_kekulize(self, mol: Chem.Mol) -> bool:
        try:
            test_mol = Chem.Mol(mol)
            Chem.Kekulize(test_mol, clearAromaticFlags=True)
            return True
        except Exception:
            return False

    def _morgan_fp(self, mol: Chem.Mol):
        return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

    def register_seen(self, smiles_list: Iterable[str]) -> int:
        added = 0
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                self._seen_fps.append(self._morgan_fp(mol))
                added += 1
        return added

    def score_one(self, smiles: str, update_seen: bool = False) -> Tier0Result:
        reasons: list[str] = []
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return Tier0Result(
                smiles=smiles,
                canonical_smiles=None,
                passed=False,
                reward=0.0,
                kekulized=False,
                qed=None,
                mw=None,
                logp=None,
                tpsa=None,
                scaffold=None,
                reasons=["invalid_smiles_parse"],
            )

        # Lightweight kekulization + sanitize check for RL feedback
        kekulized = self._try_kekulize(mol)
        if not kekulized:
            reasons.append("kekulization_failed")

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            reasons.append("sanitization_failed")
            return Tier0Result(
                smiles=smiles,
                canonical_smiles=None,
                passed=False,
                reward=0.05 if kekulized else 0.0,
                kekulized=kekulized,
                qed=None,
                mw=None,
                logp=None,
                tpsa=None,
                scaffold=None,
                reasons=reasons,
            )

        canon = Chem.MolToSmiles(mol, canonical=True)
        qed_val = float(QED.qed(mol))
        mw_val = float(Descriptors.MolWt(mol))
        logp_val = float(Descriptors.MolLogP(mol))
        tpsa_val = float(Descriptors.TPSA(mol))
        hbd_val = int(rdMolDescriptors.CalcNumHBD(mol))
        hba_val = int(rdMolDescriptors.CalcNumHBA(mol))
        rot_val = int(rdMolDescriptors.CalcNumRotatableBonds(mol))

        scaffold_smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or None

        # Warhead matching
        warheads: list[str] = []
        total_warhead_hits = 0
        for name, patt in self._warheads.items():
            hits = mol.GetSubstructMatches(patt)
            if hits:
                warheads.append(name)
                total_warhead_hits += len(hits)

        if self.cfg.require_warhead and total_warhead_hits == 0:
            reasons.append("missing_covalent_warhead")
        if total_warhead_hits > self.cfg.max_warhead_matches:
            reasons.append(f"too_many_warheads:{total_warhead_hits}")

        # Liability alerts
        liability_alerts = [
            name for name, patt in self._liabilities.items() if mol.HasSubstructMatch(patt)
        ]
        if len(liability_alerts) > self.cfg.max_liability_alerts:
            reasons.append(f"liability_alerts:{','.join(liability_alerts)}")

        # Physicochemical gates
        if qed_val < self.cfg.min_qed:
            reasons.append(f"low_qed:{qed_val:.3f}")
        if not (self.cfg.min_mw <= mw_val <= self.cfg.max_mw):
            reasons.append(f"mw_out_of_range:{mw_val:.1f}")
        if logp_val > self.cfg.max_logp:
            reasons.append(f"high_logp:{logp_val:.2f}")
        if tpsa_val > self.cfg.max_tpsa:
            reasons.append(f"high_tpsa:{tpsa_val:.1f}")
        if hbd_val > self.cfg.max_hbd:
            reasons.append(f"high_hbd:{hbd_val}")
        if hba_val > self.cfg.max_hba:
            reasons.append(f"high_hba:{hba_val}")
        if rot_val > self.cfg.max_rot_bonds:
            reasons.append(f"high_rot_bonds:{rot_val}")

        # Diversity / novelty check against seen molecules
        fp = self._morgan_fp(mol)
        max_sim = 0.0
        if self._seen_fps:
            max_sim = max(DataStructs.BulkTanimotoSimilarity(fp, self._seen_fps))
            if max_sim > self.cfg.max_tanimoto_to_seen:
                reasons.append(f"low_diversity_sim:{max_sim:.3f}")

        passed = len(reasons) == 0

        # Smooth RL reward (0..1) so partial progress gets signal
        reward = 0.0
        reward += 0.25 if kekulized else 0.0
        reward += 0.25 * min(qed_val / max(self.cfg.min_qed, 1e-6), 1.0)
        if self.cfg.require_warhead:
            reward += 0.25 if total_warhead_hits == 1 else (0.10 if total_warhead_hits > 1 else 0.0)
        else:
            reward += 0.25
        reward += 0.15 if len(liability_alerts) <= self.cfg.max_liability_alerts else 0.0
        reward += 0.10 * max(0.0, 1.0 - max_sim)
        reward = round(min(max(reward, 0.0), 1.0), 4)

        if update_seen and passed:
            self._seen_fps.append(fp)

        return Tier0Result(
            smiles=smiles,
            canonical_smiles=canon,
            passed=passed,
            reward=reward,
            kekulized=kekulized,
            qed=round(qed_val, 4),
            mw=round(mw_val, 2),
            logp=round(logp_val, 3),
            tpsa=round(tpsa_val, 2),
            scaffold=scaffold_smi,
            warheads=warheads,
            liability_alerts=liability_alerts,
            max_sim_seen=round(max_sim, 4),
            reasons=reasons,
        )

    def score_batch(
        self, smiles_list: Sequence[str], update_seen: bool = True
    ) -> list[Tier0Result]:
        return [self.score_one(s, update_seen=update_seen) for s in smiles_list]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 0 chemical & covalent filter.")
    parser.add_argument("--config", type=str, default="configs/target_kras_g12d.yaml")
    parser.add_argument("--input-csv", type=str, required=True, help="CSV with a SMILES column")
    parser.add_argument("--smiles-col", type=str, default="SMILES")
    parser.add_argument("--out-csv", type=str, default="runs/run2_universal/tier0_audit.csv")
    args = parser.parse_args()

    cfg = load_config_from_yaml(args.config)
    flt = Tier0Filter(cfg)

    in_path = Path(args.input_csv)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    passed_count = 0
    with in_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = (row.get(args.smiles_col) or "").strip()
            if not smi:
                continue
            res = flt.score_one(smi, update_seen=True)
            if res.passed:
                passed_count += 1
            flat = res.to_dict()
            flat["warheads"] = "|".join(res.warheads)
            flat["liability_alerts"] = "|".join(res.liability_alerts)
            flat["reasons"] = "|".join(res.reasons)
            rows.append(flat)

    if rows:
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {"total": len(rows), "passed": passed_count, "failed": len(rows) - passed_count}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
