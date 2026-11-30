# FK of the SO-101 URDF at q=0: joint positions and the dominant face normals of each link mesh in world.
import sys, struct, xml.etree.ElementTree as ET, numpy as np, os
urdf = sys.argv[1]; meshdir = sys.argv[2]
root = ET.parse(urdf).getroot()
def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]); Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx
def T_of(el):
    o = el.find("origin"); T = np.eye(4)
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    return T
joints = {j.find("child").get("link"): (j.get("name"), j.find("parent").get("link"), T_of(j), j.get("type"), j.find("axis").get("xyz") if j.find("axis") is not None else None) for j in root.findall("joint")}
W = {"base_link": np.eye(4)}
def world(link):
    if link in W: return W[link]
    name, parent, T, typ, ax = joints[link]
    W[link] = world(parent) @ T
    return W[link]
for link in list(joints): world(link)
print("joint origins in world at q=0 (m), axis in world:")
for link, (name, parent, T, typ, ax) in joints.items():
    if typ == "revolute":
        Tw = W[link]; a = Tw[:3, :3] @ np.array([float(v) for v in ax.split()])
        print(f"  {name:14s} p=({Tw[0,3]*1000:7.1f},{Tw[1,3]*1000:7.1f},{Tw[2,3]*1000:7.1f}) mm  axis=({a[0]:+.3f},{a[1]:+.3f},{a[2]:+.3f})")
P = {joints[l][0]: W[l][:3, 3] for l in joints if joints[l][3] == "revolute"}
def ang(v, ref):
    v = v / np.linalg.norm(v); return np.degrees(np.arccos(np.clip(abs(v @ ref), 0, 1)))
se = P["elbow_flex"] - P["shoulder_lift"]; ew = P["wrist_flex"] - P["elbow_flex"]
print(f"shoulder->elbow vector {se*1000} len {np.linalg.norm(se)*1000:.1f} angle from vertical {ang(se, np.array([0,0,1])):.2f} deg")
print(f"elbow->wrist   vector {ew*1000} len {np.linalg.norm(ew)*1000:.1f} angle from horizontal {90-ang(ew, np.array([0,0,1])):.2f} deg")
def load_stl(path):
    with open(path, "rb") as f:
        hdr = f.read(80); n = struct.unpack("<I", f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    return data["v"].astype(float)
for link in root.findall("link"):
    name = link.get("name")
    for vis in link.findall("visual"):
        m = vis.find("geometry/mesh")
        if m is None: continue
        fn = os.path.join(meshdir, os.path.basename(m.get("filename")))
        tris = load_stl(fn); T = W.get(name, np.eye(4)) @ T_of(vis)
        sc = m.get("scale"); 
        if sc: tris = tris * np.array([float(v) for v in sc.split()])
        tw = tris @ T[:3, :3].T + T[:3, 3]
        n = np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]); area = np.linalg.norm(n, axis=1) / 2
        ok = area > 1e-9; nn = n[ok] / (2 * area[ok])[:, None]; area = area[ok]
        # bucket normals (0.5 deg)
        key = np.round(nn, 2); uniq, inv = np.unique(key, axis=0, return_inverse=True)
        tot = np.bincount(inv, weights=area)
        order = np.argsort(-tot)[:6]
        bb = tw.reshape(-1, 3); lo, hi = bb.min(0) * 1000, bb.max(0) * 1000
        print(f"{name:26s} {os.path.basename(fn):36s} bbox x[{lo[0]:.0f},{hi[0]:.0f}] y[{lo[1]:.0f},{hi[1]:.0f}] z[{lo[2]:.0f},{hi[2]:.0f}]")
        for i in order:
            v = uniq[i]; print(f"      {tot[i]*1e4:7.1f} cm2  n=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f})  tilt from vertical-plane {np.degrees(np.arcsin(min(1,abs(v[2])/max(1e-9,np.linalg.norm(v))))):.1f} deg")
        break
