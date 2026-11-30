# Base geometry study for a drop-over collar: outlines of the base parts at several heights, plate holes.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part
from FreeCAD import Vector as V
import so100_pose as SP
OUT = os.environ["FC_OUTDIR"]; os.makedirs(OUT, exist_ok=True)
rep = open(os.path.join(OUT, "base_study.txt"), "w", encoding="utf-8")
def P(*a): rep.write(" ".join(str(x) for x in a) + "\n"); rep.flush()
cad = SP.load_cad()
for n in SP.LINKS["base"] + SP.LINKS["shoulder"]:
    bb = cad[n].BoundBox
    P(f"{n:32s} x[{bb.XMin:7.2f},{bb.XMax:7.2f}] y[{bb.YMin:7.2f},{bb.YMax:7.2f}] z[{bb.ZMin:7.2f},{bb.ZMax:7.2f}] vol {cad[n].Volume/1000:.1f} cm3")
plate = cad["Base_08q001"]
P("== plate slices (outer wire bbox + inner wires = holes) ==")
for yy in (1.0, 4.0, 8.0, 12.0, 15.0):
    ws = plate.slice(V(0, 1, 0), yy); ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
    o = ws[0].BoundBox
    P(f" y={yy:5.1f}: outer x[{o.XMin:.2f},{o.XMax:.2f}] z[{o.ZMin:.2f},{o.ZMax:.2f}] len {ws[0].Length:.1f}; {len(ws)-1} inner wires:")
    for w in ws[1:]:
        b = w.BoundBox
        P(f"      c=({b.Center.x:7.2f},{b.Center.z:7.2f}) size {b.XLength:.2f} x {b.ZLength:.2f}")
P("== union outline of all base-link parts at each height (what a collar must clear) ==")
parts = [cad[n] for n in SP.LINKS["base"]]
for yy in (16.5, 17.0, 18.0, 20.0, 22.0, 25.0, 30.0, 40.0, 50.0):
    bb = FreeCAD.BoundBox(); names = []
    for n in SP.LINKS["base"]:
        ws = cad[n].slice(V(0, 1, 0), yy)
        for w in ws:
            bb.add(w.BoundBox); names.append(n)
    if bb.isValid():
        P(f" y={yy:5.1f}: x[{bb.XMin:.2f},{bb.XMax:.2f}] z[{bb.ZMin:.2f},{bb.ZMax:.2f}]  parts {sorted(set(names))}")
# per-x-edge: how far inboard from the plate edge is the material at y 16..30 at each z station
P("== inboard margin from plate edge (|x|=55.5) and front/rear edges, y in 16.2..40, sampled along z ==")
import math
for yy in (16.3, 18.0, 22.0, 28.0, 36.0):
    row = []
    for zz in range(-16, 72, 4):
        xs = []
        for n in SP.LINKS["base"]:
            ws = cad[n].slice(V(0, 1, 0), yy)
            for w in ws:
                b = w.BoundBox
                if b.ZMin <= zz <= b.ZMax:
                    # intersect wire with the line z=zz at this y -> x extents
                    pl = Part.makePlane(400, 400, V(-200, yy - 200, zz), V(0, 0, 1))
                    try:
                        d, pts, info = w.distToShape(pl)
                    except Exception:
                        continue
                    for e in w.Edges:
                        for p in e.discretize(Distance=0.5):
                            if abs(p.z - zz) < 0.3: xs.append(p.x)
        row.append(f"z{zz:+4d}:{(min(xs) if xs else float('nan')):6.1f}/{(max(xs) if xs else float('nan')):6.1f}")
    P(f" y={yy}: " + " ".join(row))
P("done"); rep.close(); sys.exit(0)
