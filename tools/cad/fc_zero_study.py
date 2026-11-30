import os, sys, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part, MeshPart
from FreeCAD import Vector as V
import so100_pose as SP
OUT = os.environ["FC_OUTDIR"]; os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "zero_report.txt"), "w", encoding="utf-8")
def P(*a):
    rep.write(" ".join(str(x) for x in a) + "\n"); rep.flush()
cad = SP.load_cad()
S, A, info = SP.pose_zero(cad, +1)
P("info", {k: round(v, 3) for k, v in info.items()})
for k, (p, d) in A.items():
    P(f"axis {k:14s} point=({p.x:7.2f},{p.y:7.2f},{p.z:7.2f}) dir=({d.x:+.3f},{d.y:+.3f},{d.z:+.3f})")
# moving jaw above or below the roll axis?
jaw = S["Moving_Jaw_08d"]; rp = A["wrist_roll"][0]
P(f"moving jaw CoM y={jaw.CenterOfMass.y:.1f} (roll axis y={rp.y:.1f}) -> {'ON TOP' if jaw.CenterOfMass.y > rp.y else 'BELOW'}")
for L in SP.CHAIN:
    bb = FreeCAD.BoundBox()
    for n in SP.LINKS[L]: bb.add(S[n].BoundBox)
    P(f"link {L:10s} x[{bb.XMin:6.1f},{bb.XMax:6.1f}] y[{bb.YMin:6.1f},{bb.YMax:6.1f}] z[{bb.ZMin:6.1f},{bb.ZMax:6.1f}]")
# mass balance (servos 62 g, PLA 55 %)
def mass(n, sh): return 62.0 if n.startswith("STS3215") else sh.Volume/1000*1.24*0.55
for name, links, ax in (("distal of shoulder", SP.CHAIN[1:], "shoulder_lift"), ("distal of elbow", SP.CHAIN[2:], "elbow_flex"), ("distal of wrist", SP.CHAIN[3:], "wrist_flex")):
    m = 0; c = V(0,0,0)
    for L in links:
        for n in SP.LINKS[L]:
            w = mass(n, S[n]); m += w; c += S[n].CenterOfMass * w
    c = c * (1/m); a = A[ax][0]
    P(f"{name:20s} {m:5.0f} g  CoM dz={c.z-a.z:+6.1f} dy={c.y-a.y:+6.1f}")
for name in ["SO_ARM100_08k_116_Square", "STS3215_03a002", "SO_ARM100_08k_Mirror", "STS3215_03a003", "SO_ARM100_08k_Mirror001",
             "Wrist_Roll_Pitch_08i", "STS3215_03a_Wrist_Roll", "Wrist_Roll_08c", "STS3215_03a004", "Moving_Jaw_08d", "Rotation_Pitch_08i", "SO_ARM100_08k_Asym_Mirror_Clip", "STS3215_03a001"]:
    P(f"## {name}")
    for area, n, c, bb, f in SP.planar_faces(S[name], 80)[:22]:
        P(f"   {area/100:6.1f}cm2 n=({n.x:+.2f},{n.y:+.2f},{n.z:+.2f}) c=({c.x:6.1f},{c.y:6.1f},{c.z:6.1f}) x[{bb.XMin:.1f},{bb.XMax:.1f}] y[{bb.YMin:.1f},{bb.YMax:.1f}] z[{bb.ZMin:.1f},{bb.ZMax:.1f}]")
for L, names in SP.LINKS.items():
    for n in names:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
        MeshPart.meshFromShape(Shape=S[n], LinearDeflection=0.05, AngularDeflection=0.25, Relative=False).write(os.path.join(OUT, f"arm__{L}__{safe}.obj"))
rep.close(); sys.exit(0)
