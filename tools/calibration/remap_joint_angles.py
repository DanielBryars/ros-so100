#!/usr/bin/env python3
"""Re-map joint angles recorded under an old calibration to what the new one would have read.

The driver's mapping is linear in counts, so an angle recorded with the old calibration file
and the old URDF limits converts exactly: angle -> counts (old mapping) -> angle (new mapping).
Use it on anything that stored angles rather than counts (registration views, touch records,
episodes) when a calibration is re-zeroed, instead of recording again.

    python3 remap_joint_angles.py --old-cal old.json --new-cal new.json \
        [--old-urdf old.urdf] [--new-urdf new.urdf] in1.json in2.json ... --out-dir DIR

Each input JSON is {joint: angle} or a list of {"joints": {joint: angle}, ...} records; the
output has the same shape with the angles replaced. Joints missing from a file are left alone.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET


def urdf_limits(path):
    out = {}
    for joint in ET.parse(path).getroot().findall('joint'):
        limit = joint.find('limit')
        if limit is not None:
            out[joint.get('name')] = (float(limit.get('lower')), float(limit.get('upper')))
    return out


class Remap:
    def __init__(self, old_cal, new_cal, old_lim, new_lim):
        self.old_cal, self.new_cal, self.old_lim, self.new_lim = old_cal, new_cal, old_lim, new_lim

    def __call__(self, name, q):
        if name not in self.old_cal or name not in self.new_cal:
            return q
        lo, up = self.old_lim[name]
        c = self.old_cal[name]
        counts = c['range_min'] + (q - lo) / (up - lo) * (c['range_max'] - c['range_min'])
        lo, up = self.new_lim[name]
        c = self.new_cal[name]
        return lo + (counts - c['range_min']) / (c['range_max'] - c['range_min']) * (up - lo)

    def record(self, obj):
        if isinstance(obj, dict) and all(isinstance(v, (int, float)) for v in obj.values()):
            return {k: self(k, v) for k, v in obj.items()}
        if isinstance(obj, dict):
            return {k: (self.record(v) if k == 'joints' else v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.record(v) for v in obj]
        return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--old-cal', required=True)
    ap.add_argument('--new-cal', required=True)
    ap.add_argument('--old-urdf', help='URDF whose limits the old angles used (default: --new-urdf)')
    ap.add_argument('--new-urdf', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    with open(a.old_cal) as f:
        old_cal = json.load(f)
    with open(a.new_cal) as f:
        new_cal = json.load(f)
    new_lim = urdf_limits(a.new_urdf)
    old_lim = urdf_limits(a.old_urdf) if a.old_urdf else new_lim
    remap = Remap(old_cal, new_cal, old_lim, new_lim)
    os.makedirs(a.out_dir, exist_ok=True)
    for path in a.files:
        with open(path) as f:
            data = json.load(f)
        out = os.path.join(a.out_dir, os.path.basename(path))
        with open(out, 'w') as f:
            json.dump(remap.record(data), f)
        if isinstance(data, dict) and 'joints' not in data:
            delta = {k: round(remap(k, v) - v, 4) for k, v in data.items() if isinstance(v, (int, float))}
            print(os.path.basename(path), 'delta rad', delta)
        else:
            print(os.path.basename(path), 'remapped')


if __name__ == '__main__':
    main()
