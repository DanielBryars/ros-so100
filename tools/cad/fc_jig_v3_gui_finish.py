# Run inside the FreeCAD GUI: open the FCStd built by fc_jig_v3_fcstd.py, apply the view properties stored in its
# hand-written GuiDocument.xml through real ViewObjects, save, screenshot, quit.  env FC_FCSTD = path of the FCStd.
import os, re, traceback, zipfile
import FreeCAD, FreeCADGui
from PySide import QtCore

FC = os.environ["FC_FCSTD"]
OUTDIR = os.path.dirname(FC)
rep = open(os.path.join(OUTDIR, "gui_finish.txt"), "w", encoding="utf-8")


def P(*a):
    rep.write(" ".join(str(x) for x in a) + "\n")
    rep.flush()


def unpack(v):
    v = int(v)
    return ((v >> 24) & 255) / 255.0, ((v >> 16) & 255) / 255.0, ((v >> 8) & 255) / 255.0


def read_props():
    with zipfile.ZipFile(FC) as z:
        xml = z.read("GuiDocument.xml").decode("utf-8")
    props = {}
    for m in re.finditer(r'<ViewProvider name="([^"]+)"[^>]*>(.*?)</ViewProvider>', xml, re.S):
        d = {}
        body = m.group(2)
        b = re.search(r'name="Visibility".*?<Bool value="(true|false)"', body, re.S)
        if b: d["Visibility"] = b.group(1) == "true"
        c = re.search(r'name="ShapeColor".*?<PropertyColor value="(\d+)"', body, re.S)
        if c: d["ShapeColor"] = unpack(c.group(1))
        c = re.search(r'name="LineColor".*?<PropertyColor value="(\d+)"', body, re.S)
        if c: d["LineColor"] = unpack(c.group(1))
        t = re.search(r'name="Transparency".*?<Integer value="(\d+)"', body, re.S)
        if t: d["Transparency"] = int(t.group(1))
        props[m.group(1)] = d
    return props


state = {}


def step1():
    try:
        props = read_props()
        P("props parsed for", len(props), "objects")
        doc = FreeCAD.openDocument(FC)
        state["doc"] = doc
        # everything visible unless told otherwise (the finals, arm, axes, desk); then apply the recorded properties
        for o in doc.Objects:
            if o.ViewObject is not None and o.TypeId not in ("Spreadsheet::Sheet", "App::TextDocument"):
                o.ViewObject.Visibility = True
        n = 0
        for name, d in props.items():
            o = doc.getObject(name)
            if o is None or o.ViewObject is None:
                P("no object/viewobject for", name); continue
            v = o.ViewObject
            if "Visibility" in d: v.Visibility = d["Visibility"]
            if "ShapeColor" in d and hasattr(v, "ShapeColor"): v.ShapeColor = d["ShapeColor"]
            if "LineColor" in d and hasattr(v, "LineColor"):
                v.LineColor = d["LineColor"]
                if hasattr(v, "LineWidth"): v.LineWidth = 3.0
            if "Transparency" in d and hasattr(v, "Transparency"): v.Transparency = d["Transparency"]
            n += 1
        # hide the per-link Origin features
        for o in doc.Objects:
            if o.TypeId in ("App::Origin", "App::Plane", "App::Line") and o.ViewObject is not None:
                o.ViewObject.Visibility = False
        P("applied to", n, "objects")
        doc.recompute()
        for name in ("jig_rear_base", "jig_rear_bracket", "ForkArmR", "SO_ARM100_08k_116_Square", "axis_wrist_roll", "DeskPlane"):
            v = doc.getObject(name).ViewObject
            P(f"{name:28s} vis={v.Visibility} diffuse={tuple(round(c,2) for c in v.ShapeAppearance[0].DiffuseColor[:3]) if hasattr(v,'ShapeAppearance') else None}")
        QtCore.QTimer.singleShot(2500, step2)
    except Exception:
        P(traceback.format_exc())
        QtCore.QTimer.singleShot(500, quit_)


def step2():
    try:
        view = FreeCADGui.ActiveDocument.ActiveView
        view.setCameraType("Orthographic")
        view.viewIsometric(); view.fitAll()
        view.saveImage(os.path.join(OUTDIR, "fcstd_iso.png"), 1600, 1200, "White")
        view.viewRight(); view.fitAll()
        view.saveImage(os.path.join(OUTDIR, "fcstd_side.png"), 1600, 1200, "White")
        view.viewFront(); view.fitAll()
        view.saveImage(os.path.join(OUTDIR, "fcstd_front.png"), 1600, 1200, "White")
        view.viewIsometric(); view.fitAll()
        P("screenshots saved")
        state["doc"].save()
        P("saved", FC)
    except Exception:
        P(traceback.format_exc())
    QtCore.QTimer.singleShot(500, quit_)


def quit_():
    try:
        if "doc" in state:
            FreeCAD.closeDocument(state["doc"].Name)
    except Exception:
        P(traceback.format_exc())
    rep.close()
    FreeCADGui.getMainWindow().close()


QtCore.QTimer.singleShot(3000, step1)
