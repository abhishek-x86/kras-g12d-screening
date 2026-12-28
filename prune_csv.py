import sys
import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def mean_pairwise_diversity(smiles_list: list[str], max_sample: int = 250) -> float:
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


def main(csv_path: str = "./results/kras_g12d_balanced_1.csv"):
    df = pd.read_csv(csv_path)
    # Keep only valid SMILES
    if "SMILES_state" in df.columns:
        df = df[df["SMILES_state"] == 1].copy()
    print(f"Loaded {len(df)} valid molecules from {csv_path}")

    components = [
        "SwitchII_Asp12_Docking",
        "Synthetic_Accessibility",
        "Balanced_SLogP",
        "Drug_Likeness_QED",
        "Chemical_Stability_Alerts",
    ]
    components = [c for c in components if c in df.columns]
    dock_col = "SwitchII_Asp12_Docking"
    smi_col = "SMILES"

    # 1. Component Bottleneck & Kill-Rate Audit (score < 0.1)
    print("\n--- 1. Component Bottleneck Audit ---")
    rows = []
    for c in components:
        s = df[c].dropna()
        kill_rate = float((s < 0.1).mean())
        zero_rate = float((s == 0.0).mean())
        # Correlation with total Score and with Docking
        r_score = float(df[c].corr(df["Score"])) if "Score" in df.columns else np.nan
        r_dock = float(df[c].corr(df[dock_col])) if c != dock_col else 1.0
        rows.append({
            "component": c,
            "mean": round(float(s.mean()), 3),
            "median": round(float(s.median()), 3),
            "kill_<0.1": f"{kill_rate:.1%}",
            "exact_0": f"{zero_rate:.1%}",
            "corr_Score": round(r_score, 3),
            "corr_Dock": round(r_dock, 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # 2. Leave-One-Out Impact on Docking & Diversity (pass threshold >= 0.5)
    print("\n--- 2. Leave-One-Out Pass Audit (threshold >= 0.5) ---")
    pass_df = pd.DataFrame({c: df[c] >= 0.5 for c in components})
    all_pass = pass_df.all(axis=1)
    base_n = int(all_pass.sum())
    base_dock = df.loc[all_pass, dock_col].mean() if base_n else np.nan
    base_div = mean_pairwise_diversity(df.loc[all_pass, smi_col].tolist()) if base_n else np.nan
    print(f"Baseline (all >= 0.5): {base_n} molecules | mean Dock = {base_dock:.3f} | Diversity = {base_div:.3f}")

    loo_rows = []
    for c in components:
        if c == dock_col:
            continue
        others_pass = pass_df.drop(columns=[c]).all(axis=1)
        n = int(others_pass.sum())
        exclusive_kills = n - base_n
        dock_mean = df.loc[others_pass, dock_col].mean() if n else np.nan
        div = mean_pairwise_diversity(df.loc[others_pass, smi_col].tolist()) if n else np.nan
        loo_rows.append({
            "dropped_constraint": c,
            "exclusive_kills": exclusive_kills,
            "new_pool_n": n,
            "dock_delta": round(float(base_dock - dock_mean), 4) if n and base_n else None,
            "div_gain_if_dropped": round(float(div - base_div), 4) if n and base_n else None,
        })
    print(pd.DataFrame(loo_rows).sort_values("exclusive_kills", ascending=False).to_string(index=False))

    # 3. Redundancy Correlations (|r| > 0.60)
    print("\n--- 3. Component Redundancy (|r| > 0.60) ---")
    corr = df[components].corr()
    pairs = []
    for i in range(len(components)):
        for j in range(i + 1, len(components)):
            val = corr.iloc[i, j]
            if abs(val) > 0.60:
                pairs.append((components[i], components[j], round(float(val), 3)))
    if pairs:
        for a, b, r in sorted(pairs, key=lambda x: -abs(x[2])):
            print(f"  {a}  <-->  {b}   (r = {r})")
    else:
        print("  None found.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "./results/kras_g12d_balanced_1.csv")
