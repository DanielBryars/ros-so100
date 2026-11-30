# Paste into the FreeCAD GUI's Python console (View > Panels > Python console):
#     exec(open(r"F:\git\ros-so100\tools\cad\fc_claude_bridge.py").read())
# It polls %TEMP%\fc_claude_bridge every 250 ms for cmd_*.py files, runs each in the GUI thread with
# FreeCAD/App/FreeCADGui/Gui in scope, and writes stdout + tracebacks to the matching .out file.
# Stop it with:  FreeCAD._claude_bridge_timer.stop()
# Client side: tools/cad/fcb.py  (python fcb.py script.py   |   python fcb.py -c "print(App.ActiveDocument.Name)")
import os, sys, io, glob, traceback, tempfile
from PySide import QtCore
import FreeCAD, FreeCADGui

BRIDGE_DIR = os.environ.get("FC_BRIDGE_DIR") or os.path.join(tempfile.gettempdir(), "fc_claude_bridge")
os.makedirs(BRIDGE_DIR, exist_ok=True)
for _old in glob.glob(os.path.join(BRIDGE_DIR, "cmd_*")):
    try:
        os.remove(_old)
    except OSError:
        pass
_bridge_globals = {"FreeCAD": FreeCAD, "App": FreeCAD, "FreeCADGui": FreeCADGui, "Gui": FreeCADGui, "BRIDGE_DIR": BRIDGE_DIR}


def _bridge_poll():
    for f in sorted(glob.glob(os.path.join(BRIDGE_DIR, "cmd_*.py"))):
        try:
            with open(f, encoding="utf-8") as fh:
                src = fh.read()
            os.remove(f)
        except OSError:
            continue
        buf = io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = buf
        try:
            exec(compile(src, f, "exec"), _bridge_globals)
        except SystemExit:
            pass
        except Exception:
            buf.write(traceback.format_exc())
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        tmp = f[:-3] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(buf.getvalue())
        os.replace(tmp, f[:-3] + ".out")


_t = getattr(FreeCAD, "_claude_bridge_timer", None)
if _t is not None:
    _t.stop()
FreeCAD._claude_bridge_timer = QtCore.QTimer()
FreeCAD._claude_bridge_timer.timeout.connect(_bridge_poll)
FreeCAD._claude_bridge_timer.start(250)
FreeCAD.Console.PrintMessage("Claude bridge running, watching %s (stop: FreeCAD._claude_bridge_timer.stop())\n" % BRIDGE_DIR)
