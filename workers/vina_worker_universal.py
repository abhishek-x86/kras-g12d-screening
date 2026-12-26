import json
import os
import sys
from pathlib import Path

import numpy as np
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from vina import Vina

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rl_scoring import CovalentGeometryConfig, UniversalRlScorer
from src.selectivity import SelectivityConfig
from src.tier0_filters import load_config_from_yaml

CONFIG_PATH = REPO_ROOT / "configs/target_kras_g12d.yaml"
MUTANT_RECEPTOR = str(REPO_ROOT / "receptors/7RT1_fixed_receptor.pdbqt")
WT_RECEPTOR = str(REPO_ROOT / "receptors/7RT1_wt_gly12.pdbqt")
CENTER = [-1.810, -1.541, -25.541]
BOX_SIZE = [18.0, 18.0, 18.0]
N_CPUS = max(2, os.cpu_count() or 4)


def _load_target_atoms(pdbqt_path: str, resname: str = "ASP", resseq: str = "12") -> list[np.ndarray]:
    coords = []
    with open(pdbqt_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[17:20].strip() == resname and line[22:26].strip() == resseq:
                if line[12:16].strip() in {"OD1", "OD2", "SG", "NZ"}:
                    coords.append(np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]))
    return coords


def _init_vina(receptor_path: str) -> Vina:
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stdout, old_stderr = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        v = Vina(sf_name="vina", cpu=N_CPUS, verbosity=0)
        v.set_receptor(receptor_path)
        v.compute_vina_maps(center=CENTER, box_size=BOX_SIZE)
        return v
    finally:
        os.dup2(old_stdout, 1)
        os.dup2(old_stderr, 2)
        os.close(old_stdout)
        os.close(old_stderr)
        os.close(devnull)


def _min_polar_dist(pdbqt_pose: str, target_atoms: list[np.ndarray]) -> float | None:
    if not target_atoms:
        return None
    min_d = 99.0
    for line in pdbqt_pose.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            elem = line[76:78].strip() or line[12:16].strip()[0]
            if elem in {"N", "O", "S", "C"}:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                for tgt_xyz in target_atoms:
                    d = float(np.linalg.norm(xyz - tgt_xyz))
                    if d < min_d:
                        min_d = d
    return None if min_d == 99.0 else min_d


def _prepare_ligand_pdbqt(smi: str) -> str | None:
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
    conf = mol_h.GetConformer()
    centroid = AllChem.ComputeCentroid(conf)
    pocket = Point3D(*CENTER)
    for idx in range(mol_h.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(
            idx,
            Point3D(p.x - centroid.x + pocket.x, p.y - centroid.y + pocket.y, p.z - centroid.z + pocket.z),
        )
    prepper = MoleculePreparation()
    return PDBQTWriterLegacy.write_string(prepper.prepare(mol_h)[0])[0]


def _dock_one(engine: Vina, lig_str: str, exhaustiveness: int = 4) -> tuple[float, str]:
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stdout, old_stderr = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        engine.set_ligand_from_string(lig_str)
        engine.dock(exhaustiveness=exhaustiveness, n_poses=1)
        aff = float(engine.energies(n_poses=1)[0][0])
        pose = engine.poses(n_poses=1)
        return aff, pose
    finally:
        os.dup2(old_stdout, 1)
        os.dup2(old_stderr, 2)
        os.close(old_stdout)
        os.close(old_stderr)
        os.close(devnull)


TARGET_ATOMS = _load_target_atoms(MUTANT_RECEPTOR, resname="ASP", resseq="12")
V_MUT = _init_vina(MUTANT_RECEPTOR)
V_WT = _init_vina(WT_RECEPTOR)

SCORER = UniversalRlScorer(
    tier0_cfg=load_config_from_yaml(CONFIG_PATH),
    sel_cfg=SelectivityConfig(
        mutant_receptor=MUTANT_RECEPTOR,
        wt_receptor=WT_RECEPTOR,
        max_mutant_affinity=-8.5,
        min_delta_kcal_mol=1.5,
    ),
    cov_cfg=CovalentGeometryConfig(max_reactive_distance_a=3.5, required=True),
    log_path=REPO_ROOT / "runs/run2_universal/rl_feedback.jsonl",
)


def evaluate_mol(smi: str) -> float:
    try:
        smi = smi.strip()
        if not smi:
            return 0.0

        # Fast Tier 0 gate first — skip expensive docking if invalid / no warhead
        t0 = SCORER.tier0.score_one(smi, update_seen=False)
        if not t0.passed:
            res = SCORER.score_candidate(
                smi,
                mutant_affinity=None,
                wt_affinity=None,
                reactive_dist_a=None,
                update_seen=False,
                log_result=True,
            )
            return float(res["total_reward"])

        lig_str = _prepare_ligand_pdbqt(smi)
        if lig_str is None:
            return 0.0

        mut_aff, mut_pose = _dock_one(V_MUT, lig_str, exhaustiveness=4)
        wt_aff, _ = _dock_one(V_WT, lig_str, exhaustiveness=4)
        dist = _min_polar_dist(mut_pose, TARGET_ATOMS)

        res = SCORER.score_candidate(
            smi,
            mutant_affinity=mut_aff,
            wt_affinity=wt_aff,
            reactive_dist_a=dist,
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
