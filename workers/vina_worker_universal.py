import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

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
    PoseAwarenessConfig,
    RlRewardWeights,
    StateTrapConfig,
    StrainConfig,
    UniversalRlScorer,
)
from src.selectivity import SelectivityConfig
from src.tier0_filters import load_config_from_yaml

CONFIG_PATH = REPO_ROOT / "configs/target_kras_g12d.yaml"
RAW_CFG = yaml.safe_load(CONFIG_PATH.read_text())

MUTANT_RECEPTOR = str(REPO_ROOT / RAW_CFG["target"]["mutant_receptor_pdbqt"])
WT_RECEPTOR = str(REPO_ROOT / RAW_CFG["target"]["wildtype_receptor_pdbqt"])
GTP_REL = RAW_CFG["target"].get("active_state_receptor_pdbqt") or RAW_CFG["target"].get("gtp_active_receptor_pdbqt")
GTP_ACTIVE_RECEPTOR = str(REPO_ROOT / GTP_REL) if GTP_REL else None

VINA_GPU_DIR = Path(os.environ.get("VINA_GPU_DIR", "/kaggle/working/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1"))
VINA_GPU_BIN = str(VINA_GPU_DIR / "AutoDock-Vina-GPU-2-1")

# Comma-separated GPU IDs to use in parallel (e.g. "0,1" on Kaggle T4 x2, or "0" on single GPU)
GPU_IDS = [g.strip() for g in os.environ.get("VINA_GPU_DEVICES", "0,1").split(",") if g.strip()]
if not GPU_IDS:
    GPU_IDS = ["0"]

ACTIVE_POCKET = RAW_CFG["target"]["pockets"][0]
POCKET_ID = ACTIVE_POCKET["id"]
TARGET_RESNAME = ACTIVE_POCKET.get("target_resname")
TARGET_RESSEQ = str(ACTIVE_POCKET["target_resseq"]) if ACTIVE_POCKET.get("target_resseq") is not None else None
DEACTIVATION_ANCHORS = ACTIVE_POCKET.get("deactivation_anchors", [])

CENTER = [-1.810, -1.541, -25.541]
BOX_SIZE = [18.0, 18.0, 18.0]

BACKBONE_ATOMS = {"N", "CA", "C", "O"}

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


def _load_deactivation_anchors(pdbqt_path: str, anchors_cfg: list[dict]) -> list[dict]:
    """Load all heavy & backbone coordinates for each deactivation anchor from YAML."""
    loaded = []
    if not anchors_cfg:
        return loaded

    wanted = {
        (str(a["resname"]).strip(), str(a["resseq"]).strip()): float(a.get("max_dist_a", 4.5))
        for a in anchors_cfg
    }
    buckets: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {
        k: {"heavy": [], "backbone": []} for k in wanted
    }

    with open(pdbqt_path) as f:
        for line in f:
            if not line.startswith("ATOM") or len(line) < 54:
                continue
            key = (line[17:20].strip(), line[22:26].strip())
            if key not in buckets:
                continue
            atom_type = line[77:].strip() if len(line) > 77 else ""
            if atom_type in {"H", "HD"}:
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            buckets[key]["heavy"].append(xyz)
            if line[12:16].strip() in BACKBONE_ATOMS:
                buckets[key]["backbone"].append(xyz)

    for (resname, resseq), max_dist in wanted.items():
        if buckets[(resname, resseq)]["heavy"]:
            loaded.append({
                "id": f"{resname}{resseq}",
                "max_dist_a": max_dist,
                "heavy": np.array(buckets[(resname, resseq)]["heavy"]),
                "backbone": (
                    np.array(buckets[(resname, resseq)]["backbone"])
                    if buckets[(resname, resseq)]["backbone"]
                    else None
                ),
            })
    return loaded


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


def _split_pdbqt_models(pose_text: str, max_models: int = 3) -> list[str]:
    models = re.findall(r"(MODEL\s+\d+.*?ENDMDL)", pose_text, flags=re.DOTALL)
    return models[:max_models] if models else ([pose_text] if pose_text.strip() else [])


def _extract_heavy_coords(model_text: str) -> np.ndarray | None:
    coords = []
    for line in model_text.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            atom_type = line[77:].strip() if len(line) > 77 else ""
            if atom_type in {"H", "HD"}:
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords) if coords else None


def _pose_rmsd_spread(pose_text: str, max_models: int = 3) -> float | None:
    models = _split_pdbqt_models(pose_text, max_models=max_models)
    if len(models) < 2:
        return None
    ref = _extract_heavy_coords(models[0])
    if ref is None:
        return None
    rmsds = []
    for m in models[1:]:
        xyz = _extract_heavy_coords(m)
        if xyz is not None and xyz.shape == ref.shape:
            rmsds.append(float(np.sqrt(np.mean(np.sum((xyz - ref) ** 2, axis=1)))))
    return round(float(np.mean(rmsds)), 4) if rmsds else None


def _pose_ifp_score(pose_text: str, anchors: list[dict], backbone_cutoff_a: float = 4.5) -> float | None:
    """
    Multi-anchor IFP + mutation-resilience score (0.0 to 1.0):
      - 60% anchor coverage: fraction of deactivation anchors (ASP12, GLU62, GLU63, GLN99) contacted
      - 25% backbone engagement: favors contacts with mutation-resistant N/CA/C/O backbone atoms
      - 15% non-single-point penalty: scales down poses that rely on only 1 anchor
    """
    if not anchors:
        return None
    models = _split_pdbqt_models(pose_text, max_models=1)
    if not models:
        return None
    lig_xyz = _extract_heavy_coords(models[0])
    if lig_xyz is None:
        return None

    anchor_hits = 0
    backbone_hits = 0
    for anc in anchors:
        dists = np.linalg.norm(lig_xyz[:, None, :] - anc["heavy"][None, :, :], axis=2)
        if float(np.min(dists)) <= anc["max_dist_a"]:
            anchor_hits += 1
        if anc["backbone"] is not None:
            bb_dists = np.linalg.norm(lig_xyz[:, None, :] - anc["backbone"][None, :, :], axis=2)
            if float(np.min(bb_dists)) <= backbone_cutoff_a:
                backbone_hits += 1

    n_anc = len(anchors)
    coverage = anchor_hits / n_anc
    bb_frac = backbone_hits / n_anc
    resilience = 1.0 if anchor_hits >= 3 else (0.7 if anchor_hits == 2 else (0.25 if anchor_hits == 1 else 0.0))

    return round(0.60 * coverage + 0.25 * bb_frac + 0.15 * resilience, 4)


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


def _dock_one_gpu(receptor_path: str, lig_pdbqt: str, gpu_id: str) -> tuple[float | None, str]:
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
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

        subprocess.run(
            cmd,
            cwd=str(VINA_GPU_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        pose_text = lig_out.read_text()
        m = re.search(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)", pose_text)
        aff = float(m.group(1)) if m else None
        return aff, pose_text


def _dock_task(smi: str, is_covalent: bool, gpu_pool: Queue) -> dict | None:
    """Thread-safe docking task pinned to one GPU from gpu_pool."""
    gpu_id = gpu_pool.get()
    try:
        prepped = _prepare_ligand_pdbqt(smi)
        if prepped is None:
            return None
        mol, mol_h, e_relaxed, lig_str = prepped

        mut_aff, mut_pose = _dock_one_gpu(MUTANT_RECEPTOR, lig_str, gpu_id)
        wt_aff, _ = _dock_one_gpu(WT_RECEPTOR, lig_str, gpu_id)
        gtp_aff = _dock_one_gpu(GTP_ACTIVE_RECEPTOR, lig_str, gpu_id)[0] if GTP_ACTIVE_RECEPTOR else None

        dist = _warhead_min_dist(mol, mut_pose, TARGET_ATOMS) if is_covalent else None
        strain = _estimate_strain_kcal(mol_h, e_relaxed, mut_pose)
        ifp_score = _pose_ifp_score(mut_pose, LOADED_ANCHORS)
        pose_rmsd = _pose_rmsd_spread(mut_pose)

        return {
            "mut_aff": mut_aff,
            "wt_aff": wt_aff,
            "gtp_aff": gtp_aff,
            "dist": dist,
            "strain": strain,
            "ifp_score": ifp_score,
            "pose_rmsd": pose_rmsd,
        }
    except Exception:
        return None
    finally:
        gpu_pool.put(gpu_id)


TARGET_ATOMS = _load_target_atoms(MUTANT_RECEPTOR, TARGET_RESNAME, TARGET_RESSEQ)
LOADED_ANCHORS = _load_deactivation_anchors(MUTANT_RECEPTOR, DEACTIVATION_ANCHORS)

w_cfg = RAW_CFG.get("rl_loop", {}).get("weights", {})
s_cfg = RAW_CFG.get("strain", {})
sel_cfg = RAW_CFG.get("selectivity", {})
cov_cfg = RAW_CFG.get("covalency", {})
thr_cfg = RAW_CFG.get("thresholds", {})
st_cfg = RAW_CFG.get("state_trap", {})

SCORER = UniversalRlScorer(
    tier0_cfg=load_config_from_yaml(CONFIG_PATH),
    sel_cfg=SelectivityConfig(
        mutant_receptor=MUTANT_RECEPTOR,
        wt_receptor=WT_RECEPTOR,
        max_mutant_affinity=float(thr_cfg.get("max_binding_affinity", -8.5)),
        min_delta_kcal_mol=float(sel_cfg.get("min_delta_kcal_mol", 1.5)),
    ),
    state_cfg=StateTrapConfig(
        min_state_delta_kcal_mol=float(st_cfg.get("min_state_delta_kcal_mol", 0.5)),
        max_state_delta_kcal_mol=float(st_cfg.get("max_state_delta_kcal_mol", 2.5)),
        required=bool(st_cfg.get("required", False)),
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
    pose_cfg=PoseAwarenessConfig(),
    weights=RlRewardWeights(
        tier0=float(w_cfg.get("tier0", 0.12)),
        selectivity=float(w_cfg.get("selectivity", 0.35)),
        state_trap=float(w_cfg.get("state_trap", 0.18)),
        covalent_geometry=float(w_cfg.get("covalent_geometry", 0.20)),
        pose_quality=float(w_cfg.get("pose_quality", w_cfg.get("strain", 0.15))),
    ),
    log_path=REPO_ROOT / RAW_CFG["rl_loop"]["feedback_log"],
)


def evaluate_batch(smiles_list: list[str]) -> list[float]:
    n = len(smiles_list)
    scores = [0.0] * n
    dock_jobs: list[tuple[int, str, bool]] = []

    # 1. Sequential Tier-0 & liability pre-screen (keeps SCORER state/logs clean)
    for idx, raw_smi in enumerate(smiles_list):
        smi = raw_smi.strip()
        if not smi:
            scores[idx] = 0.0
            continue

        try:
            t0 = SCORER.tier0.score_one(smi, update_seen=False)
            non_warhead_fails = [r for r in t0.reasons if r != "missing_covalent_warhead"]
            if non_warhead_fails:
                res = SCORER.score_candidate(smi, pocket_id=POCKET_ID, update_seen=False, log_result=True)
                scores[idx] = float(res["total_reward"])
                continue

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
                scores[idx] = float(res["total_reward"])
                continue

            is_covalent = "missing_covalent_warhead" not in t0.reasons
            dock_jobs.append((idx, smi, is_covalent))
        except Exception:
            scores[idx] = 0.0

    if not dock_jobs:
        return scores

    # 2. Parallel GPU docking across VINA_GPU_DEVICES (default: GPU 0 & GPU 1)
    gpu_pool: Queue = Queue()
    for gid in GPU_IDS:
        gpu_pool.put(gid)

    max_workers = min(len(GPU_IDS), len(dock_jobs))
    dock_results: dict[int, dict | None] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_dock_task, smi, is_cov, gpu_pool): (idx, smi)
            for idx, smi, is_cov in dock_jobs
        }
        for fut in futures:
            idx, _ = futures[fut]
            dock_results[idx] = fut.result()

    # 3. Sequential final scoring & JSONL logging in original batch order
    for idx, smi, _ in dock_jobs:
        data = dock_results.get(idx)
        if data is None:
            scores[idx] = 0.0
            continue
        try:
            res = SCORER.score_candidate(
                smi,
                mutant_affinity=data["mut_aff"],
                wt_affinity=data["wt_aff"],
                reactive_dist_a=data["dist"],
                strain_kcal_mol=data["strain"],
                pocket_id=POCKET_ID,
                update_seen=True,
                log_result=True,
                gtp_active_affinity=data["gtp_aff"],
                ifp_score=data["ifp_score"],
                pose_rmsd_spread_a=data["pose_rmsd"],
            )
            scores[idx] = float(res["total_reward"])
        except Exception:
            scores[idx] = 0.0

    return scores


def main() -> None:
    raw_input = sys.stdin.read().strip()
    if not raw_input:
        sys.exit(0)
    smiles_list = [line.strip() for line in raw_input.splitlines() if line.strip()]
    scores = evaluate_batch(smiles_list)
    sys.stdout.write(json.dumps({"payload": {"docking_score": scores}}))


if __name__ == "__main__":
    main()
