# Export every leaf solid of the follower assembly as OBJ (assembly frame) and dump
# large planar faces (normal, area, centroid, z-range) as jig contact candidates.
import os, sys, time, json
import FreeCAD, Import, Mesh, MeshPart
path = os.environ["FC_STEP"]; outdir = os.environ["FC_OUTDIR"]
doc = FreeCAD.newDocument("asm"); Import.insert(path, doc.Name)
solids = []
for o in doc.Objects:
    if hasattr(o, "Shape") and not o.Shape.isNull():
        sh = o.Shape
        if sh.ShapeType == "Solid" or (sh.ShapeType in ("Compound","CompSolid") and len(sh.Solids)==1):
            solids.append((o.Label, sh))
report = {}
faces_txt = open(os.path.join(outdir, "planar_faces.txt"), "w", encoding="utf-8")
for label, sh in solids:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    m = MeshPart.meshFromShape(Shape=sh, LinearDeflection=0.05, AngularDeflection=0.25, Relative=False)
    m.write(os.path.join(outdir, safe + ".obj"))
    bb = sh.BoundBox
    report[label] = dict(file=safe + ".obj", volume_cm3=round(sh.Volume/1000, 2),
                         bbox=[round(v,2) for v in (bb.XMin,bb.YMin,bb.ZMin,bb.XMax,bb.YMax,bb.ZMax)],
                         com=[round(v,2) for v in sh.CenterOfMass])
    print(f"## {label}", file=faces_txt)
    planar = []
    for f in sh.Faces:
        if f.Surface.__class__.__name__ != "Plane" or f.Area < 150: continue
        n = f.normalAt(0.5, 0.5) if False else f.Surface.Axis
        if f.Orientation == "Reversed": n = -n
        c = f.CenterOfMass; fb = f.BoundBox
        planar.append((f.Area, n, c, fb))
    planar.sort(key=lambda p: -p[0])
    for area, n, c, fb in planar[:14]:
        print(f"   area={area/100:6.1f}cm2 n=({n.x:+.2f},{n.y:+.2f},{n.z:+.2f}) c=({c.x:7.1f},{c.y:7.1f},{c.z:7.1f}) "
              f"x[{fb.XMin:.0f},{fb.XMax:.0f}] y[{fb.YMin:.0f},{fb.YMax:.0f}] z[{fb.ZMin:.0f},{fb.ZMax:.0f}]", file=faces_txt)
faces_txt.close()
json.dump(report, open(os.path.join(outdir, "parts.json"), "w"), indent=1)
print("exported", len(solids), "solids")
sys.exit(0)
