"""Client for tools/cad/fc_claude_bridge.py: run Python inside the open FreeCAD GUI.

    python fcb.py script.py            run a file
    python fcb.py -c "print(App.ActiveDocument.Label)"
    python fcb.py --timeout 120 script.py
Writes %TEMP%/fc_claude_bridge/cmd_<n>.py, waits for cmd_<n>.out, prints it. Exit 2 on timeout.
"""
import os, sys, time, tempfile, argparse

ap = argparse.ArgumentParser()
ap.add_argument("script", nargs="?")
ap.add_argument("-c", dest="code")
ap.add_argument("--timeout", type=float, default=60.0)
a = ap.parse_args()
code = a.code if a.code is not None else open(a.script, encoding="utf-8").read()
d = os.environ.get("FC_BRIDGE_DIR") or os.path.join(tempfile.gettempdir(), "fc_claude_bridge")
if not os.path.isdir(d):
    sys.exit("bridge folder %s does not exist: paste fc_claude_bridge.py into FreeCAD's Python console first" % d)
name = os.path.join(d, "cmd_%d_%d" % (int(time.time() * 1000), os.getpid()))
with open(name + ".tmp", "w", encoding="utf-8") as fh:
    fh.write(code)
os.replace(name + ".tmp", name + ".py")
t0 = time.time()
while time.time() - t0 < a.timeout:
    if os.path.exists(name + ".out"):
        time.sleep(0.05)
        with open(name + ".out", encoding="utf-8") as fh:
            sys.stdout.write(fh.read())
        os.remove(name + ".out")
        sys.exit(0)
    time.sleep(0.1)
print("timeout: no reply from FreeCAD in %.0f s (is the bridge running? is FreeCAD busy or showing a dialog?)" % a.timeout)
sys.exit(2)
