# KRAS G12D Switch-II Pocket Inhibitor Screening (`kras-g12d-screening`)

Structure-based generative screening and selectivity audit pipeline targeting the **KRAS G12D Switch-II pocket** (`PDB: 7RT1`) while sparing **wild-type KRAS**.

## Run 1 Checkpoint Summary

- **Generated & Sanitized:** `1600` generated SMILES -> `1573` unique valid molecules (`1573` rows in `full_1600_audited_library.csv`).
- **Alerts & Novelty (`Tanimoto < 0.45`):** `936` passed (`936` novel).
- **3D Docking & Strain:** `250` docked against G12D and WT (`Bound_Strain_kcal` populated for `250`).
- **Tier-1 Leads:** `43` leads in `tier1_validated_leads.csv` (`ddG` median `0.10 kcal/mol`, min `-2.1`, max `0.6`).
- **Asp12 Salt-Bridge Check:** `0` Tier-1 leads pass `Asp12_SaltBridge_OK`, motivating non-covalent strategies (anion-pi interactions, neutral bidentate clamps, and pocket water displacement).
- **Audit Status:** `MRTX1133` positive-control and `Ala12` contact-artifact fields in `dataset_validation_audit_report.json` remain `null` pending completion.

## Top Candidate (`Benchmark_Rank 1`)

- **SMILES:** `O=C(Cc1ccc(-c2ccccc2)cc1)N1CCNCC1`
- **Composite MPO Score:** `0.7362` | **QED:** `0.9356` | **SAScore:** `1.746` | **MW:** `280.37`
- **G12D / WT Vina:** `-9.2` / `-9.0 kcal/mol` (`ddG = +0.2 kcal/mol`)
- **Bound Strain:** `1.456 kcal/mol` | **Asp12 Min Dist:** `3.90 A` | **SaltBridge OK:** `False`

![Top Candidate 2D Structure](figures/best_candidate_rank1_2d.png)
![Run 1 Screening Funnel](figures/run1_funnel_plotnine.png)
![G12D vs WT Docking Affinity](figures/g12d_vs_wt_docking.png)
![Tier-1 Distance vs Strain](figures/tier1_distance_vs_strain.png)
![Switch-II Pocket Visualization](figures/switch2_7rt1.png)

## Switch-II Pocket Geometry (`PDB: 7RT1`)

- **Box Center:** `(3.386, 5.673, -21.630)` A | **Size:** `22.0 x 22.0 x 22.0` A
- **Asp12:** `[9.096666666666666, 1.2043333333333333, -20.770666666666667]` | **Glu62:** `[4.8442727272727275, 5.603272727272728, -26.938545454545455]` | **His95:** `[-0.42109090909090907, 9.857727272727272, -20.12781818181818]` | **Tyr96:** `[0.024214285714285837, 6.028142857142859, -18.681642857142858]`

## Reproducing Plots & PyMOL Renders

```bash
uv run scripts/generate_plots.py
uv run scripts/build_readme.py
uv run scripts/render_switch2_pymol.py receptors/7rt1.pdb exhaustive_benchmark_out/docked_poses/cand_0056_g12d.pdbqt figures/switch2_7rt1.png
```
