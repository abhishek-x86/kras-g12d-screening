<div align="center">

# KRAS G12D Switch-II Pocket Inhibitor Screening

**Non-Covalent Generative Discovery & Selectivity Audit Pipeline (`PDB: 7RT1`)**

[![Target](https://img.shields.io/badge/Target-KRAS%20G12D%20(7RT1)-0f4c81.svg)](#switch-ii-pocket-architecture)
[![Counter-Screen](https://img.shields.io/badge/Counter--Screen-Wild--Type%20KRAS-2e7d32.svg)](#run-1-screening-funnel)
[![Generator](https://img.shields.io/badge/RL%20Engine-REINVENT%204-5c6bc0.svg)](#pipeline-overview)
[![Docking](https://img.shields.io/badge/Docking-AutoDock--Vina--GPU%202.1-d97706.svg)](#run-1-screening-funnel)
[![Tier-1 Leads](https://img.shields.io/badge/Tier--1%20Validated-43%20Candidates-00897b.svg)](#tier-1-lead-highlights)

</div>

---

## Overview

`kras-g12d-screening` is an open-source structure-based drug discovery pipeline designed to identify **selective, non-covalent KRAS G12D Switch-II pocket inhibitors** that engage the oncogenic **Asp12** mutation while sparing **wild-type KRAS (Gly12)**.

Rather than relying solely on permanently charged basic amines (which often incur steep desolvation penalties and permeability liabilities), this workflow audits generative candidates across conformational strain, directional Asp12 interaction geometry, and non-covalent recognition hypotheses—including **anion–$\pi$ interactions**, **neutral bidentate carboxylate clamps**, and **Switch-II water-network displacement**.

---

## Switch-II Pocket Fit & Top Contestant (`Benchmark_Rank 1`)

<table>
  <tr>
    <td width="52%" align="center">
      <img src="figures/switch2_7rt1.png" alt="Switch-II Pocket Visualization (7RT1)" width="100%"/>
      <br/>
      <sub><b>Figure 1.</b> Docked pose inside the KRAS G12D Switch-II pocket (<code>PDB: 7RT1</code>) highlighting key pocket residues (<code>Asp12</code>, <code>Glu62</code>, <code>His95</code>, <code>Tyr96</code>).</sub>
    </td>
    <td width="48%" align="center">
      <img src="figures/best_candidate_rank1_2d.png" alt="Benchmark Rank 1 2D Structure" width="95%"/>
      <br/>
      <sub><b>Figure 2.</b> 2D chemical structure of top composite MPO candidate <code>Benchmark_Rank 1</code>.</sub>
    </td>
  </tr>
</table>

### Top Candidate Profile (`Benchmark_Rank 1`)

| Property | Value | Benchmark Context |
| :--- | :--- | :--- |
| **Canonical SMILES** | `O=C(Cc1ccc(-c2ccccc2)cc1)N1CCNCC1` | Biphenylacetyl-piperazine core (`MW = 280.37 Da`) |
| **Composite MPO Score** | **`0.7362`** | Highest overall multi-parameter score in Tier-1 |
| **KRAS G12D Vina Score** | **`-9.2 kcal/mol`** | Strong pocket complementarity in `7RT1` |
| **Wild-Type KRAS Vina Score** | **`-9.0 kcal/mol`** | Selectivity margin $\Delta\Delta G = +0.2\text{ kcal/mol}$ |
| **Bound Strain Energy** | **`1.456 kcal/mol`** | Low conformational strain (well below the $6.0\text{ kcal/mol}$ gate) |
| **Pocket Proximity** | **`3.90 Å`** to `Asp12` & `Glu62` | `His95`: $6.78\text{ Å}$ \| `Tyr96`: $4.71\text{ Å}$ |
| **Drug-Likeness & Synthesis** | `QED = 0.9356` \| `SAScore = 1.746` | `0` Lipinski violations \| `Veber_Pass = True` \| `pH 7.4 Charge = +1` |

---

## Run 1 Screening Funnel & Selectivity Audit

In Run 1, a 50-step **REINVENT 4** reinforcement learning campaign generated **1,600** SMILES strings, which were filtered through physicochemical, structural alert, novelty, 3D GPU docking, and conformational strain gates:

| Pipeline Stage | Count | Pass Rate | Gate Criteria |
| :--- | :---: | :---: | :--- |
| **Generated SMILES** | `1,600` | `100.0%` | Raw REINVENT 4 Stage 1 output |
| **Sanitized & Unique Valid** | `1,573` | `98.3%` | Canonical RDKit sanitization & deduplication |
| **MedChem & Novelty Clean** | `936` | `58.5%` | Passed PAINS, Brenk, NIH, custom alerts & $\text{Tanimoto} < 0.45$ |
| **3D Cross-Docked (G12D + WT)** | `250` | `15.6%` | AutoDock-Vina-GPU 2.1 redocking + MMFF94s strain audit |
| **Tier-1 Validated Leads** | **`43`** | **`2.7%`** | High affinity + $\text{Bound Strain} \le 6.0\text{ kcal/mol}$ |
| **Canonical Asp12 Salt Bridge** | **`0`** | **`0.0%`** | Strict distance + directional angle check (`Asp12_SaltBridge_OK`) |

<p align="center">
  <img src="figures/run1_funnel_plotnine.png" alt="Run 1 Screening Funnel" width="78%"/>
  <br/>
  <sub><b>Figure 3.</b> Run 1 progressive attrition from 1,600 generated molecules down to 43 low-strain Tier-1 leads.</sub>
</p>

---

## Affinity, Strain & Pocket Geometry Analysis

<table>
  <tr>
    <td width="50%" align="center">
      <img src="figures/g12d_vs_wt_docking.png" alt="G12D vs WT Docking Affinity" width="100%"/>
      <br/>
      <sub><b>Figure 4.</b> KRAS G12D vs. Wild-Type Vina scores across all 250 cross-docked candidates (Tier-1 highlighted).</sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/tier1_distance_vs_strain.png" alt="Tier-1 Asp12 Distance vs Bound Strain" width="100%"/>
      <br/>
      <sub><b>Figure 5.</b> Tier-1 leads (<code>n = 43</code>): <code>Asp12</code> minimum heavy-atom distance vs. bound strain colored by $\Delta\Delta G$.</sub>
    </td>
  </tr>
</table>

### Key Diagnostic Findings from Run 1

1. **Conformational Strain Gate Works:** Filtering out poses above $6.0\text{ kcal/mol}$ removes high-strain false positives (several un-gated docked poses exceeded $25\text{–}60\text{ kcal/mol}$).
2. **Salt-Bridge Geometry Bottleneck:** Across all `1,573` audited molecules—including cationic scaffolds—`0` satisfied strict directional `Asp12` salt-bridge geometry, and Tier-1 selectivity margins remained modest ($\text{median }\Delta\Delta G = +0.10\text{ kcal/mol}$, range $-2.1\text{ to }+0.6\text{ kcal/mol}$).
3. **Direction for Stage 2 RL:** Rather than forcing formal cations that suffer desolvation penalties without directional payoff, Stage 2 will explicitly reward **neutral bidentate H-bond clamps**, **electron-deficient anion–$\pi$ rings** oriented toward `Asp12`, and **GFN2-xTB / explicit-solvent MD** rescoring.

---

## Tier-1 Lead Highlights

| Rank | Canonical SMILES | G12D Vina | WT Vina | $\Delta\Delta G$ | Bound Strain | Asp12 Dist | QED | MPO Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `O=C(Cc1ccc(-c2ccccc2)cc1)N1CCNCC1` | `-9.2` | `-9.0` | `+0.2` | `1.46` | `3.90 Å` | `0.94` | **`0.7362`** |
| **3** | `O=C1N=C(Cc2cn(Cc3ccc(Cl)cc3Cl)nn2)C(=O)N1` | `-9.9` | `-9.4` | `+0.5` | `5.53` | `3.44 Å` | `0.92` | **`0.6235`** |
| **5** | `Cc1c(CNc2ccccc2Cl)cnc2[nH]c(=N)[nH]c(=N)c12` | `-10.6` | `-10.3` | `+0.3` | `5.77` | `3.92 Å` | `0.51` | **`0.6089`** |
| **6** | `CNC(=O)Nc1ccc(-c2ccc(C(F)(F)F)[nH]c2=N)cc1` | `-9.4` | `-9.1` | `+0.3` | `1.17` | `3.81 Å` | `0.68` | **`0.6085`** |
| **8** | `O=S(=O)(c1ccc2ccc3nsnc3c2c1)N1CCCCC1` | `-9.5` | `-8.9` | **`+0.6`** | `5.30` | `3.38 Å` | `0.72` | **`0.6031`** |
| **9** | `Cc1cccnc1N1CCN(c2ccc3nnc(C)n3n2)CC1` | `-9.9` | `-9.7` | `+0.2` | `3.50` | `5.01 Å` | `0.71` | **`0.6003`** |

> *Note: In `results/audit/dataset_validation_audit_report.json`, `MRTX1133` positive-control benchmarks and `Ala12` contact-artifact controls (`Mut_Ala12_kcal`, `ddG_G12D_minus_Ala12`) are currently recorded as `null` pending completion.*

---

## Switch-II Pocket Architecture (`PDB: 7RT1`)

All 3D docking and geometric audits use a $22.0 \times 22.0 \times 22.0\text{ Å}$ box centered on the Switch-II allosteric pocket of `7RT1`:

| Feature / Residue | Coordinates $(x, y, z)$ in Å | Role in Pocket Audit |
| :--- | :---: | :--- |
| **Docking Box Center** | `(3.386, 5.673, -21.630)` | Encompasses P-loop, Switch-II, and $\alpha3$ helix groove |
| **Asp12** | `(9.097, 1.204, -20.771)` | Primary oncogenic G12D selectivity anchor (vs. WT `Gly12`) |
| **Glu62** | `(4.844, 5.603, -26.939)` | Switch-II polar floor & electrostatic wall |
| **His95** | `(-0.421, 9.858, -20.128)` | $\alpha3$-helix H-bond / $\pi$-stacking partner |
| **Tyr96** | `(0.024, 6.028, -18.682)` | Hydrophobic/aromatic Switch-II clamp & resistance hotspot (`Y96D`) |

---

## Repository Structure

```text
kras-g12d-screening/
├── README.md
├── .gitignore
├── figures/
│   ├── best_candidate_rank1_2d.png       # RDKit 2D depiction of Benchmark_Rank 1
│   ├── run1_funnel_plotnine.png          # Progressive screening funnel plot
│   ├── g12d_vs_wt_docking.png            # G12D vs. WT Vina affinity scatter
│   ├── tier1_distance_vs_strain.png      # Tier-1 Asp12 distance vs. bound strain
│   └── switch2_7rt1.png                  # PyMOL Switch-II binding pocket render
├── receptors/
│   └── 7rt1.pdb                          # KRAS G12D Switch-II receptor structure
├── results/
│   └── audit/
│       ├── full_1600_audited_library.csv         # Complete 1,573-molecule audit table
│       ├── tier1_validated_leads.csv             # 43 strain-gated Tier-1 leads
│       ├── validation_funnel_report.json         # Funnel counts & pocket coordinates
│       └── dataset_validation_audit_report.json  # Pose geometry & control audit
└── scripts/
    ├── generate_plots.py                 # Generates RDKit & plotnine figures
    ├── render_switch2_pymol.py           # Renders Switch-II pocket view in PyMOL
    └── build_readme.py                   # Optional automated stats updater
```

---

## Reproducing the Figures

```bash
# 1. Regenerate 2D structure and plotnine figures
uv run scripts/generate_plots.py

# 2. Render the Switch-II pocket view in PyMOL
uv run scripts/render_switch2_pymol.py \
  receptors/7rt1.pdb \
  exhaustive_benchmark_out/docked_poses/cand_0056_g12d.pdbqt \
  figures/switch2_7rt1.png
```
