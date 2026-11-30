import os, sys, time, glob
import FreeCAD, Import
root = r"D:\git\ai\lerobot-thesis\assets\SO-ARM100\STEP\SO100"
out = open(os.environ["FC_OUT"], "w", encoding="utf-8")
def P(*a):
    print(*a); print(*a, file=out); out.flush()
files = sorted(glob.glob(root + r"\*.step")) + sorted(glob.glob(root + r"\Follower_Specific\*.step"))
for f in files:
    if "Assembly" in f: continue
    t0 = time.time()
    doc = FreeCAD.newDocument("p")
    try:
        Import.insert(f, doc.Name)
    except Exception as e:
        P(f"## {os.path.relpath(f, root)}: FAILED {e}"); FreeCAD.closeDocument(doc.Name); continue
    solids = []
    for o in doc.Objects:
        if hasattr(o, "Shape") and not o.Shape.isNull():
            sh = o.Shape
            if sh.ShapeType == "Solid" or (sh.ShapeType in ("Compound","CompSolid") and len(sh.Solids)==1):
                solids.append((o.Label, sh))
    bb = FreeCAD.BoundBox()
    for _, sh in solids: bb.add(sh.BoundBox)
    P(f"## {os.path.relpath(f, root)}  ({time.time()-t0:.1f}s)  solids={len(solids)}  size={bb.XLength:.1f} x {bb.YLength:.1f} x {bb.ZLength:.1f} mm  bbox=({bb.XMin:.1f},{bb.YMin:.1f},{bb.ZMin:.1f})-({bb.XMax:.1f},{bb.YMax:.1f},{bb.ZMax:.1f})")
    for label, sh in sorted(solids, key=lambda s: -s[1].Volume)[:6]:
        b = sh.BoundBox
        # count large planar faces as jig-contact candidates
        planar = [fc for fc in sh.Faces if fc.Surface.__class__.__name__ == "Plane" and fc.Area > 400]
        P(f"   {label[:40]:40s} vol={sh.Volume/1000:7.1f} cm3  faces={len(sh.Faces)}  planar>4cm2={len(planar)}  bbox=({b.XMin:.1f},{b.YMin:.1f},{b.ZMin:.1f})-({b.XMax:.1f},{b.YMax:.1f},{b.ZMax:.1f})")
    FreeCAD.closeDocument(doc.Name)
out.close(); sys.exit(0)
