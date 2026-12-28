import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def load_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    # Flatten nested dicts (e.g. {"scores": {...}, "gates": {...}})
    return pd.json_normalize(rows, sep=".")


def mean_pairwise_diversity(smiles_list: list[str], max_sample: int = 250) -> float:
    """1 - mean pairwise Tanimoto similarity (higher = more diverse)."""
    if not HAS_RDKIT or len(smiles_list) < 2:
        return np.nan
    rng = np.random.default_rng(42)
    unique_smi = list(dict.fromkeys([s for s in smiles_list if isinstance(s, str)]))
    if len(unique_smi) > max_sample:
        unique_smi = list(rng.choice(unique_smi, size=max_sample, replace=False))
    fps = []
    for s in unique_smi:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))
    if len(fps) < 2:
        return np.nan
    sims = []
    for i in range(len(fps) - 1):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]))
    return float(1.0 - np.mean(sims))


def find_smiles_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower().endswith("smiles") or c.lower() == "smi":
            return c
    return None


def find_selectivity_col(df: pd.DataFrame) -> str | None:
    candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ["selectiv", "delta", "g12d_vs_wt", "score"])
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return candidates[0] if candidates else None


def main(jsonl_path: str = "rl_feedback.jsonl"):
    if not Path(jsonl_path).exists():
        print(f"File not found: {jsonl_path}")
        sys.exit(1)

    df = load_jsonl(jsonl_path)
    print(f"Loaded {len(df)} records with {len(df.columns)} flattened fields.")

    smi_col = find_smiles_col(df)
    sel_col = find_selectivity_col(df)
    print(f"SMILES column:      {smi_col}")
    print(f"Selectivity column: {sel_col}")

    # Detect boolean pass/fail gates (or 0/1 columns)
    gate_cols = []
    for c in df.columns:
        if c in (smi_col, sel_col):
            continue
        s = df[c].dropna()
        if len(s) == 0:
            continue
        if pd.api.types.is_bool_dtype(df[c]):
            gate_cols.append(c)
        elif set(s.unique()).issubset({0, 1}) and s.nunique() == 2:
            gate_cols.append(c)

    if gate_cols:
        print(f"\n--- Boolean Gate Audit ({len(gate_cols)} gates) ---")
        gate_df = df[gate_cols].fillna(False).astype(bool)
        all_pass = gate_df.all(axis=1)
        base_sel = df.loc[all_pass, sel_col].mean() if sel_col and all_pass.any() else np.nan
        base_div = (
            mean_pairwise_diversity(df.loc[all_pass, smi_col].tolist())
            if smi_col and all_pass.any()
            else np.nan
        )

        rows = []
        for g in gate_cols:
            others_pass = gate_df.drop(columns=[g]).all(axis=1)
            exclusive_kills = int((others_pass & ~gate_df[g]).sum())
            pass_rate = float(gate_df[g].mean())

            # Leave-one-out: compare keeping all vs dropping g
            loo_sel = df.loc[others_pass, sel_col].mean() if sel_col and others_pass.any() else np.nan
            sel_lift = (base_sel - loo_sel) if (not np.isnan(base_sel) and not np.isnan(loo_sel)) else np.nan

            loo_div = (
                mean_pairwise_diversity(df.loc[others_pass, smi_col].tolist())
                if smi_col and others_pass.any()
                else np.nan
            )
            div_drop = (loo_div - base_div) if (not np.isnan(base_div) and not np.isnan(loo_div)) else np.nan

            rows.append({
                "gate": g,
                "pass_rate": round(pass_rate, 3),
                "exclusive_kills": exclusive_kills,
                "sel_lift": round(sel_lift, 4) if not np.isnan(sel_lift) else None,
                "div_drop": round(div_drop, 4) if not np.isnan(div_drop) else None,
            })

        report = pd.DataFrame(rows).sort_values("exclusive_kills", ascending=False)
        print(report.to_string(index=False))
        print("\nTip: High exclusive_kills + near-zero/negative sel_lift + high div_drop = prime candidate to prune.")
    else:
        print("\nNo boolean pass/fail gate columns detected automatically.")

    # Redundancy correlation across numeric score/filter columns
    num_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if df[c].nunique() > 1
    ]
    if len(num_cols) >= 2:
        print(f"\n--- High Redundancy Pairs (|r| > 0.85) ---")
        corr = df[num_cols].corr().abs()
        pairs = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                val = corr.iloc[i, j]
                if val > 0.85:
                    pairs.append((num_cols[i], num_cols[j], round(float(val), 3)))
        if pairs:
            for a, b, r in sorted(pairs, key=lambda x: -x[2]):
                print(f"  {a}  <-->  {b}   (r = {r})")
        else:
            print("  None found.")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "rl_feedback.jsonl"
    main(path)
