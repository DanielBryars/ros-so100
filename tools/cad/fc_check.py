import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import FreeCAD, Part, Mesh
import so100_pose as SP

OUT = os.environ["FC_OUTDIR"]
f = open(os.path.join(OUT, "check.txt"), "w")


def P(*a):
    f.write(" ".join(str(x) for x in a) + "\n")
    f.flush()


jig = Part.Shape()
jig.read(os.path.join(OUT, "so100_homing_jig.step"))
cad = SP.load_cad()
plate = cad["Base_08q001"]
com = jig.common(plate)
P("common volume", round(com.Volume, 2), "bbox", com.BoundBox)
for s in com.Solids:
    P("  solid", round(s.Volume, 2), s.BoundBox)
for yy in (0.5, 2.0, 4.0, 8.0, 12.0, 15.5):
    ws = plate.slice(FreeCAD.Vector(0, 1, 0), yy)
    ws.sort(key=lambda w: -w.BoundBox.DiagonalLength)
    w = ws[0]
    P(f"y={yy}: outer x[{w.BoundBox.XMin:.2f},{w.BoundBox.XMax:.2f}] z[{w.BoundBox.ZMin:.2f},{w.BoundBox.ZMax:.2f}] len={w.Length:.1f} nverts={len(w.Vertexes)}")
mm = Mesh.Mesh(os.path.join(OUT, "so100_homing_jig.stl"))
P("stl facets", mm.CountFacets, "solid", mm.isSolid(), "nonmanifold", mm.hasNonManifolds(),
  "selfint", mm.hasSelfIntersections(), "volume_cm3", round(mm.Volume / 1000, 1))
f.close()
sys.exit(0)
