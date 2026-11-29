import json
from pathlib import Path
import pandas as pd

AUDIT_DIR = Path("results/audit")
df_full = pd.read_csv(AUDIT_DIR / "full_1600_audited_library.csv")
df_tier1 = pd.read_csv(AUDIT_DIR / "tier1_validated_leads.csv")
funnel = json.loads((AUDIT_DIR / "validation_funnel_report.json").read_text(encoding="utf-8"))

fc = funnel["funnel_counts"]
pg = funnel["pocket_geometry"]
best = df_tier1.sort_values("Composite_MPO_Score", ascending=False).iloc[0]

header = (
    "# KRAS G12D Switch-II Pocket Inhibitor Screening (`kras-g12d-screening`)\n\n"
    "Structure-based generative screening and selectivity audit pipeline targeting the "
    "**KRAS G12D Switch-II pocket** (`PDB: 7RT1`) while sparing **wild-type KRAS**.\n\n"
    "## Run 1 Checkpoint Summary\n\n"
    f"- **Generated & Sanitized:** `{fc['total_generated_smiles']}` generated SMILES -> `{fc['unique_sanitized_valid']}` unique valid molecules (`{len(df_full)}` rows in `full_1600_audited_library.csv`).\n"
    f"- **Alerts & Novelty (`Tanimoto < 0.45`):** `{fc['passed_pains_brenk_nih_custom_alerts']}` passed (`{fc['passed_novelty_tanimoto_lt_045']}` novel).\n"
    f"- **3D Docking & Strain:** `{fc['gpu_redocked_3d_g12d_and_wt']}` docked against G12D and WT (`Bound_Strain_kcal` populated for `{fc['strain_populated_count']}`).\n"
    f"- **Tier-1 Leads:** `{fc['tier1_validated_leads']}` leads in `tier1_validated_leads.csv` (`ddG` median `{df_tier1['Selectivity_ddG_kcal'].median():.2f} kcal/mol`, min `{df_tier1['Selectivity_ddG_kcal'].min():.1f}`, max `{df_tier1['Selectivity_ddG_kcal'].max():.1f}`).\n"
    f"- **Asp12 Salt-Bridge Check:** `{fc['tier1_with_asp12_salt_bridge']}` Tier-1 leads pass `Asp12_SaltBridge_OK`, motivating non-covalent strategies (anion-pi interactions, neutral bidentate clamps, and pocket water displacement).\n"
    "- **Audit Status:** `MRTX1133` positive-control and `Ala12` contact-artifact fields in `dataset_validation_audit_report.json` remain `null` pending completion.\n\n"
    f"## Top Candidate (`Benchmark_Rank {int(best['Benchmark_Rank'])}`)\n\n"
    f"- **SMILES:** `{best['Canonical_SMILES']}`\n"
    f"- **Composite MPO Score:** `{best['Composite_MPO_Score']:.4f}` | **QED:** `{best['QED']:.4f}` | **SAScore:** `{best['SAScore']:.3f}` | **MW:** `{best['MW']:.2f}`\n"
    f"- **G12D / WT Vina:** `{best['G12D_Vina_kcal']:.1f}` / `{best['WT_Vina_kcal']:.1f} kcal/mol` (`ddG = {best['Selectivity_ddG_kcal']:+.1f} kcal/mol`)\n"
    f"- **Bound Strain:** `{best['Bound_Strain_kcal']:.3f} kcal/mol` | **Asp12 Min Dist:** `{best['Asp12_Min_Dist_A']:.2f} A` | **SaltBridge OK:** `{best['Asp12_SaltBridge_OK']}`\n\n"
    "![Top Candidate 2D Structure](figures/best_candidate_rank1_2d.png)\n"
    "![Run 1 Screening Funnel](figures/run1_funnel_plotnine.png)\n"
    "![G12D vs WT Docking Affinity](figures/g12d_vs_wt_docking.png)\n"
    "![Tier-1 Distance vs Strain](figures/tier1_distance_vs_strain.png)\n"
    "![Switch-II Pocket Visualization](figures/switch2_7rt1.png)\n\n"
    "## Switch-II Pocket Geometry (`PDB: 7RT1`)\n\n"
    f"- **Box Center:** `({pg['center_x']:.3f}, {pg['center_y']:.3f}, {pg['center_z']:.3f})` A | **Size:** `{pg['size_x']} x {pg['size_y']} x {pg['size_z']}` A\n"
    f"- **Asp12:** `{pg['asp12_coord']}` | **Glu62:** `{pg['glu62_coord']}` | **His95:** `{pg['his95_coord']}` | **Tyr96:** `{pg['tyr96_coord']}`\n\n"
    "## Reproducing Plots & PyMOL Renders\n\n"
    "```bash\n"
    "uv run scripts/generate_plots.py\n"
    "uv run scripts/build_readme.py\n"
    "uv run scripts/render_switch2_pymol.py receptors/7rt1.pdb exhaustive_benchmark_out/docked_poses/cand_0056_g12d.pdbqt figures/switch2_7rt1.png\n"
    "```\n"
)

Path("README.md").write_text(header, encoding="utf-8")
print("Wrote README.md successfully.")
