import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rl_scoring import (
    CovalentGeometryConfig,
    RlRewardWeights,
    StrainConfig,
    UniversalRlScorer,
)
from src.selectivity import SelectivityConfig
from src.tier0_filters import load_config_from_yaml

CONFIG_PATH = REPO_ROOT / "configs/target_kras_g12d.yaml"
RAW_CFG = yaml.safe_load(CONFIG_PATH.read_text())

MUTANT_RECEPTOR = str(REPO_ROOT / RAW_CFG["target"]["mutant_receptor_pdbqt"])
WT_RECEPTOR = str(REPO_ROOT / RAW_CFG["target"]["wildtype_receptor_pdbqt"])
VINA_GPU_DIR = Path(os.environ.get("VINA_GPU_DIR", "/kaggle/working/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1"))
VINA_GPU_BIN = str(VINA_GPU_DIR / "AutoDock-Vina-GPU-2-1")

ACTIVE_POCKET = RAW_CFG["target"]["pockets"][0]
POCKET_ID = ACTIVE_POCKET["id"]
TARGET_RESNAME = ACTIVE_POCKET.get("target_resname")
TARGET_RESSEQ = str(ACTIVE_POCKET["target_resseq"]) if ACTIVE_POCKET.get("target_resseq") is not None else None

CENTER = [-1.810, -1.541, -25.541]
BOX_SIZE = [18.0, 18.0, 18.0]

WARHEAD_PATTERNS = {
    name: Chem.MolFromSmarts(smarts)
    for name, smarts in RAW_CFG.get("covalency", {}).get("allowed_warheads", {}).items()
}
EXTRA_LIABILITY_PATTERNS = {
    name: Chem.MolFromSmarts(smarts)
    for name, smarts in RAW_CFG.get("liability_extra_smarts", {}).items()
}


def _load_target_atoms(pdbqt_path: str, resname: str | None, resseq: str | None) -> list[np.ndarray]:
    if not resname or not resseq:
        return []
    coords = []
    with open(pdbqt_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[17:20].strip() == resname and line[22:26].strip() == resseq:
                if line[12:16].strip() in {"OD1", "OD2", "SG", "NZ"}:
                    coords.append(np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return coords


def _find_extra_liabilities(mol: Chem.Mol) -> list[str]:
    return [name for name, pat in EXTRA_LIABILITY_PATTERNS.items() if pat is not None and mol.HasSubstructMatch(pat)]


def _pose_to_rdkit_mol(pdbqt_pose: str) -> Chem.Mol | None:
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate
        pdbqt_mol = PDBQTMolecule(pdbqt_pose, is_dlg=False, skip_typing=True)
        mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
        if mols and mols[0] is not None:
            return mols[0]
    except Exception:
        pass
    return None


def _warhead_min_dist(mol: Chem.Mol, pdbqt_pose: str, target_atoms: list[np.ndarray]) -> float | None:
    if not target_atoms:
        return None
    pose_mol = _pose_to_rdkit_mol(pdbqt_pose)
    if pose_mol is None:
        return None

    pose_noh = Chem.RemoveHs(pose_mol)
    conf = pose_noh.GetConformer()
    warhead_idxs = set()
    for pat in WARHEAD_PATTERNS.values():
        if pat is not None:
            for match in pose_noh.GetSubstructMatches(pat):
                warhead_idxs.update(match)

    idxs = list(warhead_idxs) if warhead_idxs else list(range(pose_noh.GetNumAtoms()))
    min_d = 99.0
    for i in idxs:
        p = conf.GetAtomPosition(i)
        xyz = np.array([p.x, p.y, p.z])
        for tgt_xyz in target_atoms:
            d = float(np.linalg.norm(xyz - tgt_xyz))
            if d < min_d:
                min_d = d
    return None if min_d == 99.0 else min_d


def _mmff_energy(mol_h: Chem.Mol) -> float | None:
    props = AllChem.MMFFGetMoleculeProperties(mol_h)
    if props is None:
        return None
    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
    return float(ff.CalcEnergy()) if ff is not None else None


def _estimate_strain_kcal(mol_h_relaxed: Chem.Mol, e_relaxed: float | None, pdbqt_pose: str) -> float | None:
    if e_relaxed is None:
        return None
    pose_mol = _pose_to_rdkit_mol(pdbqt_pose)
    if pose_mol is None:
        return None

    mol_docked = Chem.AddHs(Chem.RemoveHs(pose_mol), addCoords=True)
    heavy_idxs = [a.GetIdx() for a in mol_docked.GetAtoms() if a.GetAtomicNum() > 1]
    props = AllChem.MMFFGetMoleculeProperties(mol_docked)
    if props is None:
        return None
    ff = AllChem.MMFFGetMoleculeForceField(mol_docked, props)
    if ff is None:
        return None
    for atom_idx in heavy_idxs:
        ff.MMFFAddPositionConstraint(atom_idx, 0.0, 1000.0)
    ff.Minimize(maxIts=50)
    return max(0.0, float(ff.CalcEnergy()) - e_relaxed)


def _prepare_ligand_pdbqt(smi: str) -> tuple[Chem.Mol, Chem.Mol, float | None, str] | None:
    mol = Chem.MolFromSmiles(smi)
    if not mol:
        return None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            return None

    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)
    e_relaxed = _mmff_energy(mol_h)

    conf = mol_h.GetConformer()
    centroid = AllChem.ComputeCentroid(conf)
    pocket = Point3D(*CENTER)
    for idx in range(mol_h.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(
            idx,
            Point3D(p.x - centroid.x + pocket.x, p.y - centroid.y + pocket.y, p.z - centroid.z + pocket.z),
        )

    prep = MoleculePreparation()
    mol_setups = prep.prepare(mol_h)
    pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        return None
    return mol, mol_h, e_relaxed, pdbqt_str


def _dock_one_gpu(receptor_path: str, lig_pdbqt: str) -> tuple[float | None, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        lig_in = tmp / "lig.pdbqt"
        lig_out = tmp / "lig_out.pdbqt"
        lig_in.write_text(lig_pdbqt)

        cmd = [
            VINA_GPU_BIN,
            "--receptor", receptor_path,
            "--ligand", str(lig_in),
            "--out", str(lig_out),
            "--center_x", str(CENTER[0]),
            "--center_y", str(CENTER[1]),
            "--center_z", str(CENTER[2]),
            "--size_x", str(BOX_SIZE[0]),
            "--size_y", str(BOX_SIZE[1]),
            "--size_z", str(BOX_SIZE[2]),
            "--thread", "1024",
            "--search_depth", "16",
            "--opencl_binary_path", str(VINA_GPU_DIR),
        ]
        subprocess.run(cmd, cwd=str(VINA_GPU_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        pose_text = lig_out.read_text()
        m = re.search(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)", pose_text)
        aff = float(m.group(1)) if m else None
        return aff, pose_text


TARGET_ATOMS = _load_target_atoms(MUTANT_RECEPTOR, TARGET_RESNAME, TARGET_RESSEQ)
w_cfg = RAW_CFG.get("rl_loop", {}).get("weights", {})
s_cfg = RAW_CFG.get("strain", {})
sel_cfg = RAW_CFG.get("selectivity", {})
cov_cfg = RAW_CFG.get("covalency", {})
thr_cfg = RAW_CFG.get("thresholds", {})

SCORER = UniversalRlScorer(
    tier0_cfg=load_config_from_yaml(CONFIG_PATH),
    sel_cfg=SelectivityConfig(
        mutant_receptor=MUTANT_RECEPTOR,
        wt_receptor=WT_RECEPTOR,
        max_mutant_affinity=float(thr_cfg.get("max_binding_affinity", -8.5)),
        min_delta_kcal_mol=float(sel_cfg.get("min_delta_kcal_mol", 1.5)),
    ),
    cov_cfg=CovalentGeometryConfig(
        max_reactive_distance_a=float(cov_cfg.get("max_reactive_distance_a", 3.5)),
        required=bool(cov_cfg.get("required", True)),
    ),
    strain_cfg=StrainConfig(
        max_strain_kcal_mol=float(s_cfg.get("max_strain_kcal_mol", 5.0)),
        zero_reward_kcal_mol=float(s_cfg.get("zero_reward_kcal_mol", 15.0)),
        required=bool(s_cfg.get("required", False)),
    ),
    weights=RlRewardWeights(
        tier0=float(w_cfg.get("tier0", 0.20)),
        selectivity=float(w_cfg.get("selectivity", 0.50)),
        covalent_geometry=float(w_cfg.get("covalent_geometry", 0.20)),
        strain=float(w_cfg.get("strain", 0.10)),
    ),
    log_path=REPO_ROOT / RAW_CFG["rl_loop"]["feedback_log"],
)


def evaluate_mol(smi: str) -> float:
    try:
        smi = smi.strip()
        if not smi:
            return 0.0

        t0 = SCORER.tier0.score_one(smi, update_seen=False)
        if not t0.passed:
            res = SCORER.score_candidate(smi, pocket_id=POCKET_ID, update_seen=False, log_result=True)
            return float(res["total_reward"])

        mol_check = Chem.MolFromSmiles(smi)
        extra_alerts = _find_extra_liabilities(mol_check) if mol_check else []
        if extra_alerts:
            res = SCORER.score_candidate(
                smi,
                extra_liability_alerts=extra_alerts,
                pocket_id=POCKET_ID,
                update_seen=False,
                log_result=True,
            )
            return float(res["total_reward"])

        prepped = _prepare_ligand_pdbqt(smi)
        if prepped is None:
            return 0.0
        mol, mol_h, e_relaxed, lig_str = prepped

        mut_aff, mut_pose = _dock_one_gpu(MUTANT_RECEPTOR, lig_str)
        wt_aff, _ = _dock_one_gpu(WT_RECEPTOR, lig_str)
        dist = _warhead_min_dist(mol, mut_pose, TARGET_ATOMS)
        strain = _estimate_strain_kcal(mol_h, e_relaxed, mut_pose)

        res = SCORER.score_candidate(
            smi,
            mutant_affinity=mut_aff,
            wt_affinity=wt_aff,
            reactive_dist_a=dist,
            strain_kcal_mol=strain,
            pocket_id=POCKET_ID,
            update_seen=True,
            log_result=True,
        )
        return float(res["total_reward"])
    except Exception:
        return 0.0


def main() -> None:
    raw_input = sys.stdin.read().strip()
    if not raw_input:
        sys.exit(0)
    smiles_list = [line.strip() for line in raw_input.splitlines() if line.strip()]
    scores = [evaluate_mol(s) for s in smiles_list]
    sys.stdout.write(json.dumps({"payload": {"docking_score": scores}}))


if __name__ == "__main__":
    main()
