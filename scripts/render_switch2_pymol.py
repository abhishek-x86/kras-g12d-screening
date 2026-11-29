import json
import sys
from pathlib import Path
from pymol import cmd

rec_path = sys.argv[1] if len(sys.argv) > 1 else "receptors/7rt1.pdb"
lig_path = sys.argv[2] if len(sys.argv) > 2 else "exhaustive_benchmark_out/docked_poses/cand_0056_g12d.pdbqt"
out_png = sys.argv[3] if len(sys.argv) > 3 else "figures/switch2_7rt1.png"

funnel_path = Path("results/audit/validation_funnel_report.json")
cx, cy, cz = 3.386, 5.673, -21.630
if funnel_path.exists():
    pg = json.loads(funnel_path.read_text(encoding="utf-8")).get("pocket_geometry", {})
    cx, cy, cz = pg.get("center_x", cx), pg.get("center_y", cy), pg.get("center_z", cz)

Path(out_png).parent.mkdir(parents=True, exist_ok=True)
cmd.reinitialize()
cmd.load(rec_path, "receptor")
cmd.load(lig_path, "ligand")

cmd.bg_color("white")
cmd.hide("everything")
cmd.show("cartoon", "receptor")
cmd.color("gray75", "receptor")

# Key Switch-II pocket residues: Asp12, Glu62, His95, Tyr96
pocket_sel = "receptor and resi 12+62+95+96"
cmd.show("sticks", pocket_sel)
cmd.util.cbaw(pocket_sel)

# Docked candidate
cmd.show("sticks", "ligand")
cmd.color("teal", "ligand and elem C")
cmd.set("stick_radius", 0.22)
cmd.set("ray_shadows", 0)
cmd.set("antialias", 2)

cmd.origin(position=[cx, cy, cz])
cmd.zoom(f"({pocket_sel}) or ligand", buffer=6.0)
cmd.ray(1600, 1200)
cmd.png(out_png, dpi=300)
