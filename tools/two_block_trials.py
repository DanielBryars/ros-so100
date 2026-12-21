#!/usr/bin/env python3
"""Two blocks (a white and an orange Duplo) on the real arm with nobody at the bench: the arm puts both blocks at given
places, a policy runs with one of them meant, and so on down a list.

    <ROS sourced, python of the so100 venv> tools/two_block_trials.py <tag> <plan.json> [--first N] [--hours 3]

plan.json: {"policies": {name: checkpoint}, "trials": [{"layout": n, "white": [x, y, yaw_deg], "orange": [...],
"policy": name, "told": "white"|"orange"|null}, ...]}. A trial has the steps and settings of tools/policy_eval_places.sh
(450 ticks from the leader's rest pose). The scripted expert puts the blocks back, seeing one block at a time
(tools/one_block_cam.py). Needs the drivers and cameras running and the leader lying at rest.

The place told is where the block was seen just before the trial. trials.csv has where both blocks lay and what became of
them. Blocks a little off their place, or turned, do not matter: where they lay is what counts. Stops, parked and torque
off, when a block cannot be found or reached, after two trials running that could not be set up, after two policy runs
without an end, or at the time limit.
"""
import argparse, csv, json, math, os, re, signal, subprocess, sys, time      # noqa: E401
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]; os.chdir(REPO); sys.path[:0] = [str(REPO / 'tools'), str(REPO / 'ros2_ws/src/so100_expert')]
from one_block_cam import only  # noqa: E402
from so100_expert.perception import DUPLO_HEIGHT, Camera, Perception  # noqa: E402

PY = sys.executable; HOME = Path.home(); CS = HOME / 'claude-scratch'; T0 = time.time()
CAM = Camera('ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')
NEAR, WIDE = ((0.10, 0.42), (-0.33, 0.33)), ((0.0, 0.44), (-0.36, 0.35))
TOL_M, TOL_DEG, SEP = 0.03, 30.0, 0.08
CLEAR = 0.10      # m: the other block no nearer than this to the place where one is put down


class Stop(Exception):
    pass


def log(s):
    print('%s %s' % (time.strftime('%H:%M:%S'), s), flush=True)


def spawn(cmd, out=None):
    f = open(out, 'w') if out else subprocess.DEVNULL
    return subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def end(p, sig=signal.SIGTERM):
    if p is None:
        return
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass
    try:
        p.wait(5)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.wait()


def relay_off():
    for pat in ('[r]os2 launch so100_lerobot teleop_real', '[s]o100_sim/teleop_relay'):
        subprocess.run(['pkill', '-TERM', '-f', pat])
    time.sleep(1)


def home():
    relay_off()
    r = subprocess.run([PY, 'tools/look_around.py', '--home'], capture_output=True, text=True, timeout=90)
    for li in (r.stdout + r.stderr).splitlines():
        if 'refused' in li or 'no joint' in li:
            log('   home: ' + li.strip()[:150])


def grab(path):
    Path(path).unlink(missing_ok=True)
    for _ in range(3):
        subprocess.run(['timeout', '20', '/usr/bin/python3', str(CS / 'grab_frame.py'), '/overhead_cam/image_raw', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = cv2.imread(str(path))
        if im is not None:
            return im
    raise Stop('no picture from the overhead camera')


def see(im):
    """-> {colour: {'at': 'table' | 'wide' | 'bowl' | None, 'xy', 'yaw' (deg), 'face'}}"""
    out = {}
    for c in ('white', 'orange'):
        o = only(im, c); r = {'at': None, 'xy': None, 'yaw': None, 'face': ''}
        per = Perception(CAM, workspace=NEAR); bowl = per.find_bowl(o)
        if bowl is None:
            raise Stop('the bowl is not seen')
        for at, ws in (('table', NEAR), ('wide', WIDE)):
            per.workspace = ws; b = per.find_block(o, exclude_xy=bowl.xy, exclude_radius=0.13)
            if b is not None:
                r = {'at': at, 'xy': [float(v) for v in b.xy], 'yaw': math.degrees(b.yaw), 'face': per.block_face(o, b)[0]}; break
        else:
            b = per.find_block_in_bowl(o, bowl.xy, 0.10, 0.02 + DUPLO_HEIGHT)
            if b is not None and b.area_px >= 900:
                r.update(at='bowl', xy=[float(v) for v in b.xy])
        out[c] = r
    return out


def words(s):
    return ', '.join('%s %s' % (c, {'table': 'at %.3f %.3f turned %.0f, %s' % (*r['xy'], r['yaw'], r['face']) if r['yaw'] is not None else '', 'wide': 'beside the workspace at %.3f %.3f' % tuple(r['xy'] or (0, 0)), 'bowl': 'in the bowl', None: 'NOT SEEN'}[r['at']]) for c, r in s.items())


def off(r, want):
    turn = abs((r['yaw'] - want[2] + 90) % 180 - 90)
    return math.dist(r['xy'], want[:2]), turn


def expert(colour, want, at, out, drop=False):
    cam = spawn([PY, '-u', 'tools/one_block_cam.py', colour], str(out) + '_cam.log'); time.sleep(2.5)
    a = ['-p', 'bowl_floor_z:=0.02', '-p', 'reset_to:=[%.4f, %.4f, %.1f]' % tuple(want or (0, 0, 0)), '-p', 'place_tol:=0.0', '-p', 'save_images:=' + str(out),
         '-p', 'image_topic:=/one_block/overhead/image_raw', '-p', 'wrist_topic:=/one_block/wrist/image_raw']
    if drop:      # into the bowl: how a block lying on its side is got flat again (policy_eval_places.sh)
        a = [v for k in range(0, len(a), 2) if 'reset_to' not in a[k + 1] and 'place_tol' not in a[k + 1] for v in a[k:k + 2]]
        a += ['-p', 'episodes:=1', '-p', 'place_z:=0.0', '-p', 'bowl_drop_z:=0.14', '-p', 'closed_on_air:=-0.08']
    else:
        a += ['-p', 'episodes:=0', '-p', 'robot_reset:=true'] if at == 'bowl' else ['-p', 'episodes:=1', '-p', 'move_block:=true']
    if at == 'wide':
        a += ['-p', 'workspace:=[0.0, 0.44, -0.36, 0.35]']
    p = spawn(['bash', 'tools/expert.sh', 'real', *a], str(out) + '.log')
    try:
        p.wait(300)
    except subprocess.TimeoutExpired:
        log('   expert: no end within 300 s')
    end(p); end(cam)
    t = Path(str(out) + '.log').read_text(errors='replace')
    for li in t.splitlines():
        if re.search(r'FAILED|cannot be reached|block lost|giving up|Error', li):
            log('   expert: ' + re.sub(r'^\[\w+\] \[[\d.]+\] \[expert\]: ', '', li)[:170])
    return t


def lay(tr, d):
    """Both blocks to their places. -> what is seen then"""
    tries = {'white': 0, 'orange': 0}; drops = 0; n = 0
    while True:
        home(); n += 1; s = see(grab(d / ('lay%d.png' % n))); log('   seen: ' + words(s))
        for c, r in s.items():
            if r['at'] is None:
                raise Stop('the %s block is not seen' % c)
        side = [c for c, r in s.items() if r['at'] == 'table' and r['face'] == 'side']
        if side and drops < 4 and 'bowl' not in [r['at'] for r in s.values()]:
            drops += 1; log('   %s lies on its side: into the bowl to turn it (drop %d)' % (side[0], drops))
            t = expert(side[0], None, 'table', d / ('drop%d_%s' % (drops, side[0])), drop=True); tries[side[0]] = 0
            if 'unreachable' in t or 'cannot be reached' in t:
                raise Stop('the %s block lies on its side out of reach' % side[0])      # 21 Dec: a block dropped beside the base; the drops ran out and the next trial was set up with it still on its side
            continue
        if side:
            raise Stop('the %s block still lies on its side after %d drops' % (side[0], drops))
        todo = []
        for c in ('white', 'orange'):
            r = s[c]
            if r['at'] == 'table':
                mm, deg = off(r, tr[c])
                if mm <= TOL_M and deg <= TOL_DEG:
                    continue
            todo.append(c)
        sep = math.dist(s['white']['xy'], s['orange']['xy'])
        todo = [c for c in todo if tries[c] < 3]
        if not todo:
            bad = [c for c, r in s.items() if r['at'] != 'table']
            if bad or sep < SEP:
                return None
            return s
        c = todo[0]      # the one in the bowl first, then the one farther from its place
        if len(todo) > 1 and s[todo[1]]['at'] == 'bowl' and s[c]['at'] != 'bowl':
            c = todo[1]
        o = 'orange' if c == 'white' else 'white'
        if s[o]['at'] == 'table' and math.dist(s[o]['xy'], tr[c][:2]) < CLEAR and o in todo:
            c, o = o, c      # the place is taken by the other block: that one first, also when this one comes from the bowl (left out until 17 Dec: both runs lost a block to it)
        tries[c] += 1; log('   %s to %.3f %.3f turned %.0f (go %d)' % (c, *tr[c], tries[c]))
        t = expert(c, tr[c], s[c]['at'], d / ('put%d_%s' % (n, c)))
        if 'cannot be reached, not even low' in t:
            raise Stop('the %s block is out of reach' % c)


def trial(tr, ck, d, s):
    name = tr['policy']; pre = d / name
    spawn(['ros2', 'launch', 'so100_lerobot', 'teleop_real.launch.py'], d / 'teleop.log'); time.sleep(7)
    im = grab(str(pre) + '_before.png'); b = see(im)      # at the leader's rest pose; the jaws may hide a block: then as seen with the arm away
    lay_now = {c: b[c] if b[c]['at'] == 'table' else s[c] for c in s}
    log('   before: ' + words(lay_now)); told = tr['told']; arg = []
    if told:
        arg = ['-p', 'target_xy:=%.3f,%.3f' % tuple(lay_now[told]['xy'])]
    relay_off()
    films = [spawn([PY, 'tools/topic_video.py', t, '%s_%s.mp4' % (pre, n)]) for t, n in (('/overhead_cam/image_raw', 'trial'), ('/wrist_cam/image_raw', 'wrist'))]
    films.append(spawn([PY, 'tools/joint_log.py', '%s_joints.csv' % pre])); plog = Path('%s_policy.log' % pre)
    pol = spawn(['bash', 'tools/policy.sh', 'real', ck, '-p', 'max_steps:=450', '-p', 'log_every:=5.0', *arg], plog); ticks = None
    for _ in range(100):
        time.sleep(0.5); m = re.search(r'after (\d+) ticks', plog.read_text(errors='replace'))
        if m or pol.poll() is not None:
            ticks = int(m.group(1)) if m else None; break
    end(pol); time.sleep(2)
    for f in films:
        end(f)
    home(); a = see(grab(str(pre) + '_after.png')); res = {}
    for c in ('white', 'orange'):
        res[c] = 'bowl' if a[c]['at'] == 'bowl' else 'not seen' if a[c]['at'] is None else 'moved %.0f mm' % (1000 * math.dist(a[c]['xy'], lay_now[c]['xy']))
    return lay_now, ticks, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tag'); ap.add_argument('plan'); ap.add_argument('--first', type=int, default=1); ap.add_argument('--last', type=int, default=999); ap.add_argument('--hours', type=float, default=3.0)
    a = ap.parse_args(); plan = json.loads(Path(a.plan).read_text()); out = CS / ('two_blocks_%s_%s' % (a.tag, time.strftime('%Y%m%d_%H%M%S'))); out.mkdir()
    (out / 'plan.json').write_text(json.dumps(plan, indent=1)); f = open(out / 'trials.csv', 'w', newline=''); w = csv.writer(f)
    w.writerow(['trial', 'layout', 'policy', 'told'] + [c + k for c in ('white', 'orange') for k in ('_x', '_y', '_yaw', '_face')] + ['ticks', 'white_end', 'orange_end']); f.flush()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stop('told to stop')))
    log('%d trials -> %s' % (len(plan['trials']), out)); skipped = noend = 0
    try:
        for ck in plan['policies'].values():
            if not Path(ck).is_dir():
                raise Stop('no checkpoint ' + ck)
        subprocess.run(['pw-play', str(HOME / '.cache/so100_cues/keep clear.wav')], stderr=subprocess.DEVNULL); time.sleep(4)
        for n, tr in enumerate(plan['trials'], 1):
            if n < a.first or n > a.last:
                continue
            if time.time() - T0 > a.hours * 3600:
                raise Stop('time limit')
            d = out / ('t%02d' % n); d.mkdir(); log('== trial %d, layout %s, %s, told %s' % (n, tr['layout'], tr['policy'], tr['told'])); s = lay(tr, d)
            if s is None:
                skipped += 1; log('   not set up: skipped')
                if skipped >= 2:
                    raise Stop('two trials running could not be set up')
                continue
            skipped = 0; b, ticks, res = trial(tr, plan['policies'][tr['policy']], d, s); noend = 0 if ticks else noend + 1
            w.writerow([n, tr['layout'], tr['policy'], tr['told'] or ''] + [v for c in ('white', 'orange') for v in (round(b[c]['xy'][0], 3), round(b[c]['xy'][1], 3), round(b[c]['yaw']), b[c]['face'])] + [ticks, res['white'], res['orange']]); f.flush()
            log('   RESULT trial %d %s told %s: white %s, orange %s (ticks %s)' % (n, tr['policy'], tr['told'], res['white'], res['orange'], ticks))
            if noend >= 2:
                raise Stop('two policy runs without an end')
        log('all trials done')
    except Stop as e:
        log('STOPPED: %s' % e)
    except Exception as e:      # whatever it is, the arm gets parked
        log('STOPPED by an error: %r' % e)
    finally:
        for pat in ('[s]o100_expert.expert_node', '[t]ools/one_block_cam.py', '[t]ools/topic_video.py'):
            subprocess.run(['pkill', '-TERM', '-f', pat])
        r = subprocess.run(['bash', str(CS / 'places_end.sh')], capture_output=True, text=True, timeout=200); log('end: ' + ' | '.join(r.stdout.strip().splitlines()[-3:])); log('two_block_trials: done')


if __name__ == '__main__':
    main()
