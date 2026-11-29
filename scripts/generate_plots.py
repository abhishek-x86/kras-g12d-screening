import json
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

AUDIT_DIR = Path("results/audit")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

df_full = pd.read_csv(AUDIT_DIR / "full_1600_audited_library.csv")
df_tier1 = pd.read_csv(AUDIT_DIR / "tier1_validated_leads.csv")
with open(AUDIT_DIR / "validation_funnel_report.json", encoding="utf-8") as f:
    funnel = json.load(f)

# 1. 2D organic structure of best contestant (highest Composite_MPO_Score in Tier-1)
best = df_tier1.sort_values("Composite_MPO_Score", ascending=False).iloc[0]
mol = Chem.MolFromSmiles(best["Canonical_SMILES"])
if mol is not None:
    Draw.MolToFile(mol, str(FIG_DIR / "best_candidate_rank1_2d.png"), size=(750, 520), kekulize=True)

# 2. Try plotnine first, else scienceplots, else matplotlib
try:
    from plotnine import (
        ggplot, aes, geom_col, geom_point, geom_abline, geom_vline, geom_hline,
        geom_histogram, labs, theme_bw, theme, element_text, scale_fill_manual,
        coord_flip
    )

    fc = funnel["funnel_counts"]
    funnel_df = pd.DataFrame({
        "Stage": [
            "Generated", "Unique Valid", "Alerts & Novelty",
            "Docked G12D+WT", "Tier-1 Leads", "Asp12 SaltBridge"
        ],
        "Count": [
            fc["total_generated_smiles"],
            fc["unique_sanitized_valid"],
            fc["passed_pains_brenk_nih_custom_alerts"],
            fc["gpu_redocked_3d_g12d_and_wt"],
            fc["tier1_validated_leads"],
            fc["tier1_with_asp12_salt_bridge"],
        ],
        "Order": range(6),
    })
    funnel_df["Stage"] = pd.Categorical(
        funnel_df["Stage"], categories=funnel_df["Stage"], ordered=True
    )

    p_funnel = (
        ggplot(funnel_df, aes(x="Stage", y="Count", fill="Stage"))
        + geom_col(show_legend=False)
        + labs(title="Run 1 Screening Funnel", x="", y="Molecules")
        + theme_bw()
        + theme(axis_text_x=element_text(rotation=25, hjust=1))
    )
    p_funnel.save(FIG_DIR / "run1_funnel_plotnine.png", dpi=300, width=7, height=4.5)

    docked = df_full.dropna(subset=["G12D_Vina_kcal", "WT_Vina_kcal"]).copy()
    docked["Tier1"] = docked["Benchmark_Rank"].isin(set(df_tier1["Benchmark_Rank"]))
    p_dock = (
        ggplot(docked, aes(x="WT_Vina_kcal", y="G12D_Vina_kcal", color="Tier1"))
        + geom_point(alpha=0.75, size=2.2)
        + geom_abline(intercept=0, slope=1, linetype="dashed")
        + labs(
            title="KRAS G12D vs. WT Docking Affinity (n=250)",
            x="WT Vina Score (kcal/mol)",
            y="G12D Vina Score (kcal/mol)",
        )
        + theme_bw()
    )
    p_dock.save(FIG_DIR / "g12d_vs_wt_docking.png", dpi=300, width=6, height=5)

    p_tier1 = (
        ggplot(df_tier1, aes(x="Asp12_Min_Dist_A", y="Bound_Strain_kcal", color="Selectivity_ddG_kcal"))
        + geom_point(size=3.2)
        + geom_vline(xintercept=4.0, linetype="dashed")
        + labs(
            title="Tier-1 Leads (n=43): Asp12 Distance vs. Bound Strain",
            x="Asp12 Min Distance (A)",
            y="Bound Strain (kcal/mol)",
            color="ddG (kcal/mol)",
        )
        + theme_bw()
    )
    p_tier1.save(FIG_DIR / "tier1_distance_vs_strain.png", dpi=300, width=6.5, height=5)
    print("Generated plots using plotnine.")

except ImportError:
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science", "grid"])
        print("Using scienceplots style.")
    except ImportError:
        plt.style.use("seaborn-v0_8-whitegrid")
        print("Using matplotlib fallback style.")

    fc = funnel["funnel_counts"]
    stages = ["Generated", "Unique\nValid", "Alerts &\nNovelty", "Docked\nG12D+WT", "Tier-1", "Asp12\nSaltBridge"]
    counts = [
        fc["total_generated_smiles"],
        fc["unique_sanitized_valid"],
        fc["passed_pains_brenk_nih_custom_alerts"],
        fc["gpu_redocked_3d_g12d_and_wt"],
        fc["tier1_validated_leads"],
        fc["tier1_with_asp12_salt_bridge"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    axes[0].bar(stages, counts, color="#2B5C8F")
    axes[0].set_title("Run 1 Funnel")
    axes[0].set_ylabel("Molecules")
    axes[0].tick_params(axis="x", labelsize=8, rotation=20)

    docked = df_full.dropna(subset=["G12D_Vina_kcal", "WT_Vina_kcal"])
    axes[1].scatter(docked["WT_Vina_kcal"], docked["G12D_Vina_kcal"], alpha=0.5, s=22, label="Docked (250)")
    axes[1].scatter(df_tier1["WT_Vina_kcal"], df_tier1["G12D_Vina_kcal"], s=32, label="Tier-1 (43)")
    lims = [-11.5, -5.5]
    axes[1].plot(lims, lims, "--", color="gray", linewidth=1)
    axes[1].set_xlim(lims); axes[1].set_ylim(lims)
    axes[1].set_xlabel("WT Vina (kcal/mol)"); axes[1].set_ylabel("G12D Vina (kcal/mol)")
    axes[1].set_title("G12D vs. WT Affinity")
    axes[1].legend(fontsize=8)

    sc = axes[2].scatter(df_tier1["Asp12_Min_Dist_A"], df_tier1["Bound_Strain_kcal"], c=df_tier1["Selectivity_ddG_kcal"], cmap="coolwarm", s=40)
    plt.colorbar(sc, ax=axes[2], label="ddG (kcal/mol)")
    axes[2].axvline(4.0, linestyle="--", color="gray", linewidth=1)
    axes[2].set_xlabel("Asp12 Min Dist (A)"); axes[2].set_ylabel("Bound Strain (kcal/mol)")
    axes[2].set_title("Tier-1 Pocket Fit & Strain")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "kras_g12d_run1_overview.png", dpi=300)
    plt.close()
