import os, sys, math
import FreeCAD, Import
out = open(os.environ["FC_OUT"], "w", encoding="utf-8")
def P(*a):
    print(*a); print(*a, file=out); out.flush()
def cyls(sh, rmin=2.0, rmax=13.5, amin=20.0):
    res = []
    for f in sh.Faces:
        s = f.Surface
        if s.__class__.__name__ != "Cylinder": continue
        if not (rmin <= s.Radius <= rmax) or f.Area < amin: continue
        ax = s.Axis; c = s.Center
        res.append((f.Area, s.Radius, ax, c, f.BoundBox))
    res.sort(key=lambda r: -r[0])
    return res
# --- servo part in its own frame ---
doc = FreeCAD.newDocument("p"); Import.insert(r"D:\git\ai\lerobot-thesis\assets\SO-ARM100\STEP\SO100\STS3215_03a.step", doc.Name)
sh = [o.Shape for o in doc.Objects if hasattr(o,"Shape") and not o.Shape.isNull()][0]
P("## STS3215_03a local frame, bbox", sh.BoundBox)
for area, r, ax, c, bb in cyls(sh)[:12]:
    P(f"   cyl r={r:5.2f} area={area:7.1f} axis=({ax.x:+.2f},{ax.y:+.2f},{ax.z:+.2f}) center=({c.x:6.2f},{c.y:6.2f},{c.z:6.2f}) z[{bb.ZMin:.1f},{bb.ZMax:.1f}]")
FreeCAD.closeDocument(doc.Name)
# --- assembly ---
doc = FreeCAD.newDocument("asm"); Import.insert(r"D:\git\ai\lerobot-thesis\assets\SO-ARM100\STEP\SO100\Follower_Specific\SO_5DOF_ARM100_Assembly.step", doc.Name)
solids = {}
for o in doc.Objects:
    if hasattr(o,"Shape") and not o.Shape.isNull():
        s = o.Shape
        if s.ShapeType == "Solid" or (s.ShapeType in ("Compound","CompSolid") and len(s.Solids)==1):
            solids[o.Label] = s
for label in sorted(solids):
    if not label.startswith("STS3215") and label != "Passive_Horn_01": continue
    sh = solids[label]
    P(f"## {label}  com=({sh.CenterOfMass.x:.1f},{sh.CenterOfMass.y:.1f},{sh.CenterOfMass.z:.1f})")
    for area, r, ax, c, bb in cyls(sh)[:8]:
        P(f"   cyl r={r:5.2f} area={area:7.1f} axis=({ax.x:+.2f},{ax.y:+.2f},{ax.z:+.2f}) center=({c.x:7.2f},{c.y:7.2f},{c.z:7.2f})")
# base plate top/bottom faces
for label in ("Base_08q001", "Base_08q002"):
    sh = solids[label]
    P(f"## {label} faces with normal along Y")
    for f in sh.Faces:
        if f.Surface.__class__.__name__ != "Plane" or f.Area < 100: continue
        n = f.Surface.Axis
        if f.Orientation == "Reversed": n = -n
        if abs(n.y) > 0.99:
            c = f.CenterOfMass; bb = f.BoundBox
            P(f"   n.y={n.y:+.0f} area={f.Area/100:6.1f}cm2 y={c.y:6.2f} x[{bb.XMin:.0f},{bb.XMax:.0f}] z[{bb.ZMin:.0f},{bb.ZMax:.0f}]")
out.close(); sys.exit(0)
