import sys
from pathlib import Path
from pymol import cmd

rec_path = sys.argv[1] if len(sys.argv) > 1 else "receptors/7rt1.pdb"
lig_path = sys.argv[2] if len(sys.argv) > 2 else "exhaustive_benchmark_out/docked_poses/cand_0056_g12d.pdbqt"
out_png = sys.argv[3] if len(sys.argv) > 3 else "figures/switch2_7rt1.png"

Path(out_png).parent.mkdir(parents=True, exist_ok=True)
cmd.reinitialize()
cmd.load(rec_path, "receptor")
if lig_path and Path(lig_path).exists():
    cmd.load(lig_path, "ligand")

cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.hide("everything")

# Solid light-gray protein cartoon without color bleeding or dark backfaces
cmd.show("cartoon", "receptor and polymer.protein")
cmd.set("cartoon_color", "gray85")
cmd.set("cartoon_fancy_helices", 1)
cmd.set("cartoon_smooth_loops", 1)
cmd.set("two_sided_lighting", 1)

if "ligand" in cmd.get_names():
    pocket_sc = "byres ((ligand expand 4.2) and polymer.protein) and not (name N+O+C)"
    cmd.show("sticks", pocket_sc)
    cmd.util.cbaw(pocket_sc)
    cmd.color("slate", f"({pocket_sc}) and elem C")
    cmd.set("stick_radius", 0.17, pocket_sc)

    cmd.show("sticks", "ligand")
    cmd.color("teal", "ligand and elem C")
    cmd.set("stick_radius", 0.25, "ligand")

    cmd.orient("ligand")
    cmd.turn("y", 180)
    cmd.center("ligand")
    cmd.zoom("ligand", 5.0)
else:
    cmd.zoom("receptor and polymer.protein and resi 12+62+95+96", 6.0)

cmd.set("stick_ball", 0)
cmd.set("ray_shadows", 0)
cmd.set("antialias", 2)
cmd.set("ambient", 0.45)
cmd.set("direct", 0.55)

cmd.ray(1600, 1200)
cmd.png(out_png, dpi=300)
