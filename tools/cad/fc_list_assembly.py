# FreeCADCmd script: load a STEP file, list every leaf solid with label, bbox and volume.
# Usage: freecadcmd fc_list_assembly.py   (path and output taken from env FC_STEP / FC_OUT)
import os, sys, time
import FreeCAD, Import
path = os.environ["FC_STEP"]; out = open(os.environ["FC_OUT"], "w", encoding="utf-8")
def P(*a):
    print(*a); print(*a, file=out); out.flush()
t0 = time.time()
doc = FreeCAD.newDocument("asm")
Import.insert(path, doc.Name)
P(f"loaded {path} in {time.time()-t0:.1f}s; {len(doc.Objects)} objects")
rows = []
for o in doc.Objects:
    if not hasattr(o, "Shape") or o.Shape.isNull():
        continue
    sh = o.Shape
    if sh.ShapeType == "Solid" or (sh.ShapeType in ("Compound", "CompSolid") and len(sh.Solids) == 1):
        bb = sh.BoundBox
        rows.append((o.Label, sh.Volume, bb, o.TypeId))
rows.sort(key=lambda r: -r[1])
P(f"{'label':48s} {'vol_cm3':>8s}  {'xmin':>7s} {'xmax':>7s}  {'ymin':>7s} {'ymax':>7s}  {'zmin':>7s} {'zmax':>7s}")
for label, vol, bb, tid in rows:
    P(f"{label[:48]:48s} {vol/1000:8.1f}  {bb.XMin:7.1f} {bb.XMax:7.1f}  {bb.YMin:7.1f} {bb.YMax:7.1f}  {bb.ZMin:7.1f} {bb.ZMax:7.1f}")
allbb = FreeCAD.BoundBox()
for _, _, bb, _ in rows: allbb.add(bb)
P("overall bbox:", allbb)
P("solids:", len(rows))
out.close()
sys.exit(0)
