#!/usr/bin/env python3
"""Cut continuous teleoperation into episodes with nobody touching a keyboard.

The operator repeats one cycle: put the block on the table, take the hand away, drive the leader
from its rest pose to pick the block up and drop it in the bowl, bring the leader back to rest.
This node watches the commanded pose and the overhead camera and drives the recorder's services:

    WAIT       until the leader is at rest, the overhead image has been still for `still_s` (the
               hand is out of view) and a block lies on the table           -> says "go"
    ARMED      the leader starts to move (`move_tol`)                       -> /recorder/start, "recording"
               (the recorder's `preroll_s` buffer puts the second before the move into the episode)
    RECORDING  the leader is back at rest and steady for `settle_s`         -> check, then
               /recorder/save ("saved 3 of 50, reset the block") or /recorder/discard ("not in the
               bowl, discarded, reset the block")
    Stuck in WAIT for `hint_s` it says why: "rest the leader", "hands clear", "I cannot see the block".
    Everything is spoken (pre-rendered by tools/render_cues.py, else spd-say); no beeps.

    tools/record_auto.sh real [repo_id]      # dual_arm drive, cameras and teleop_real running
    tools/record_auto.sh sim  [repo_id]      # sim.launch.py teleop:=true running
    finish:  ros2 service call /recorder/finish std_srvs/srv/Trigger   (or Ctrl-C the script)

Rest pose: `rest_pose` (six radians) or, if empty, the first pose the leader holds steady for 2 s
after launch: leave the leader at rest while this starts. Real: block and bowl come from the
expert's overhead detector. Sim: from /sim/target_truth, and the block is re-placed with
/sim/reset after every episode. `check:=false` saves every episode without looking.
Runs under the venv python like the recorder (the detector needs scipy).
"""
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
REPO = Path(os.environ.get('SO100_REPO', os.path.expanduser('~/git/ros-so100')))
SOUNDS = '/usr/share/sounds/freedesktop/stereo/'


class AutoEpisode(Node):
    def __init__(self):
        super().__init__('auto_episode')
        d = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
        self.sim = bool(d('sim', False))
        self.action_topic = d('action_topic', '/joint_command' if self.sim else '/follower/joint_command')
        self.image_topic = d('image_topic', '/overhead_cam/image_rect' if self.sim else '/overhead_cam/image_raw')
        rest = list(d('rest_pose', [float('nan')]))
        self.rest = np.array(rest, float) if len(rest) == 6 else None
        self.rest_tol = float(d('rest_tol', 0.45))            # rad, largest joint error that still counts as "at rest"
        self.still_s = float(d('still_s', 1.0))               # s of unchanged overhead image before arming
        self.still_frac = float(d('still_frac', 0.004))       # fraction of pixels allowed to change between samples
        self.still_level = int(d('still_level', 18))          # grey levels that count as a change
        self.settle_s = float(d('settle_s', 0.7))             # s at rest that end an episode
        self.min_episode_s = float(d('min_episode_s', 3.0))
        self.move_tol = float(d('move_tol', 0.015))            # rad the command must move from its armed value to start an episode
        self.target = int(d('target', 0))                     # episodes wanted: counts are spoken "3 of 50"; 0: just the count
        self.hint_s = float(d('hint_s', 5.0))                 # s stuck in WAIT before the reason is spoken
        self.why_since = 0.0; self.hinted = False
        self.armed_frac = float(d('armed_frac', 0.02))        # while armed: image change that means a hand, with the leader untouched
        self.false_start_s = float(d('false_start_s', 6.0))   # s for the leader to get clear of rest after a start
        self.suspect_s = float(d('suspect_s', 1.0)); self.suspect = None
        self.trace = deque(maxlen=60)
        self.left_rest = False
        self.rearm_s = float(d('rearm_s', 1.0))               # s after an episode before the scene is looked at again
        self.max_episode_s = float(d('max_episode_s', 90.0))
        self.check = bool(d('check', True))
        self.sounds = bool(d('sounds', True))
        self.cue_dir = Path(d('cue_dir', str(Path.home() / '.cache' / 'so100_cues')))   # spoken counts, tools/render_cues.py
        self.sim_reset = bool(d('sim_reset', True))
        self.bowl_xy = np.array(d('bowl_xy', [0.263, -0.1675]), float)   # sim only
        self.bowl_r = float(d('bowl_radius', 0.075))
        self.min_gain_px = int(d('min_gain_px', 300))         # real: growth of the block-sized blob in the bowl

        self.q = None; self.q_hist = deque(maxlen=40)         # commanded pose, 2 s of it at 20 Hz
        self.img = None; self.small = None; self.changed = 1.0; self.still_since = None
        self.truth = None
        self.create_subscription(JointState, self.action_topic, self.on_action, 1)
        self.create_subscription(Image, self.image_topic, self.on_image, qos_profile_sensor_data)
        if self.sim:
            self.create_subscription(PointStamped, '/sim/target_truth', lambda m: setattr(self, 'truth', np.array([m.point.x, m.point.y, m.point.z])),
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.reset_cli = self.create_client(Trigger, '/sim/reset')
        elif self.check:
            sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
            from so100_expert.perception import DUPLO_HEIGHT, Camera, Perception
            self.per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
            self.duplo_h = DUPLO_HEIGHT
        self.rec = {n: self.create_client(Trigger, '/recorder/' + n) for n in ('start', 'save', 'discard')}
        self.status_pub = self.create_publisher(String, '/auto_episode/status', 1)

        self.state = 'WAIT'; self.t_state = time.monotonic(); self.rest_since = None
        self.in_bowl0 = 0; self.saved = 0; self.discarded = 0; self.why = ''; self.last_look = 0.0; self.ready = False
        self.create_timer(0.05, self.tick)
        self.create_timer(2.0, self.report)
        self.get_logger().info('auto episodes (%s): action %s, image %s, rest pose %s' % (
            'sim' if self.sim else 'real', self.action_topic, self.image_topic,
            np.round(self.rest, 2) if self.rest is not None else 'learned from the first 2 s the leader holds still'))

    # ---- inputs ---------------------------------------------------------------------------------
    def on_action(self, m):
        dd = dict(zip(m.name, m.position))
        if all(j in dd for j in JOINTS):
            self.q = np.array([dd[j] for j in JOINTS])

    def on_image(self, m):
        if m.encoding not in ('rgb8', 'bgr8'):
            return
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        now = time.monotonic()
        if self.small is not None and now - self.small[1] < 0.1:      # stillness is sampled at 10 Hz
            return
        self.img = a[:, :, ::-1] if m.encoding == 'rgb8' else a        # BGR for the detector
        g = a[::4, ::4].astype(np.int16).sum(axis=2) // 3
        if self.small is not None:
            self.changed = float((np.abs(g - self.small[0]) > self.still_level).mean())
            if self.changed > self.still_frac:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = now
        self.small = (g, now)

    # ---- helpers --------------------------------------------------------------------------------
    def cue(self, sound=None, *say):
        """Play a sound, then speak each of `say`: a pre-rendered <cue_dir>/<phrase>.wav (tools/render_cues.py) or spd-say."""
        if not self.sounds:
            return
        env = dict(os.environ); env.setdefault('XDG_RUNTIME_DIR', '/run/user/%d' % os.getuid())
        cmds = []
        if sound:
            cmds.append(['pw-play', SOUNDS + sound + '.oga'])
        for phrase in say:
            if phrase:
                wav = self.cue_dir / (phrase + '.wav')
                cmds.append(['pw-play', str(wav)] if wav.exists() else ['spd-say', '-w', phrase])

        def play():
            for c in cmds:
                try:
                    subprocess.call(c, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except OSError:
                    pass
        threading.Thread(target=play, daemon=True).start()

    def call(self, name, then=None):
        cli = self.rec[name]
        if not cli.service_is_ready():
            self.get_logger().warning('/recorder/%s not available' % name)
            if then:
                then(False, 'recorder not available')
            return
        f = cli.call_async(Trigger.Request())
        if then:
            f.add_done_callback(lambda fut: then(fut.result().success, fut.result().message))

    def look(self):
        """(block on the table, block-sized blob in the bowl in px). Real: overhead detector; sim: truth."""
        if not self.check:
            return True, 0
        if self.sim:
            if self.truth is None:
                return False, 0
            inside = np.linalg.norm(self.truth[:2] - self.bowl_xy) < self.bowl_r and self.truth[2] < 0.06
            return (not inside), (1000 if inside else 0)
        if self.img is None:
            return False, 0
        img = np.ascontiguousarray(self.img)
        bowl = self.per.find_bowl(img)
        blk = self.per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        inb = self.per.find_block_in_bowl(img, bowl.xy, 0.10, 0.02 + self.duplo_h) if bowl else None
        return blk is not None, (inb.area_px if inb else 0)

    def hint(self, why, say):
        """Note why WAIT is not arming; say it once if it has lasted `hint_s`."""
        now = time.monotonic()
        if why != self.why:
            self.why, self.why_since, self.hinted = why, now, False
        elif not self.hinted and now - self.why_since > self.hint_s:
            self.hinted = True
            self.cue(None, say)

    def go(self, state, why=''):
        self.state, self.t_state, self.why = state, time.monotonic(), why
        self.why_since, self.hinted = self.t_state, False
        self.get_logger().info('%s%s' % (state, (': ' + why) if why else ''))

    def report(self):
        s = '%s  saved %d  discarded %d  image change %.4f  %s' % (self.state, self.saved, self.discarded, self.changed, self.why)
        self.status_pub.publish(String(data=s))

    # ---- the state machine ----------------------------------------------------------------------
    def tick(self):
        now = time.monotonic()
        if self.q is None:
            return
        self.q_hist.append(self.q)
        steady = len(self.q_hist) == self.q_hist.maxlen and np.ptp(np.array(self.q_hist), axis=0).max() < 0.02
        if self.rest is None:
            if steady:
                self.rest = self.q.copy()
                self.get_logger().info('rest pose learned: %s' % np.round(self.rest, 3))
            return
        at_rest = np.abs(self.q - self.rest).max() < self.rest_tol
        if not at_rest:
            self.rest_since = None
        elif self.rest_since is None:
            self.rest_since = now
        still = self.sim or (self.still_since is not None and now - self.still_since >= self.still_s)

        if self.state == 'WAIT':
            if not (at_rest and still):
                self.hint('leader not at rest' if not at_rest else 'overhead image changing', 'rest the leader' if not at_rest else 'hands clear')
                return
            if now - self.last_look < 0.5:
                return
            self.last_look = now
            on_table, in_bowl = self.look()
            if not on_table:
                self.hint('no block on the table', 'i cannot see the block')
                return
            self.in_bowl0 = in_bowl
            self.q_armed = self.q.copy()
            self.cue(None, 'go')
            self.go('ARMED', 'waiting for the leader to move')
        elif self.state == 'ARMED':
            # the follower shows in the overhead image as soon as the leader moves, long before it is
            # out of rest_tol: a commanded move starts the episode, a changing image without one is a hand
            # (8 Dec: with the test the other way round, the first twitch of the follower disarmed it
            # and whole demonstrations went by unrecorded.) The leader at rest reads the same encoder
            # ticks (1.5 mrad each), so a few ticks of change with a changing image is the arm too.
            # Second lesson, same day: the arm fills the middle of the image, and a twitch of the
            # resting leader (a tick or two) already changes more pixels than still_frac. So while
            # armed only a large change with the leader untouched counts as a hand (armed_frac).
            # Third: the image can change before the command is seen to move, so a large change only
            # disarms if the leader has still not moved `suspect_s` later.
            moved = np.abs(self.q - self.q_armed).max()
            self.trace.append((round(now - self.t_state, 2), round(float(moved), 4), round(self.changed, 4)))
            if not at_rest or moved > self.move_tol:
                self.left_rest = False
                self.call('start', lambda ok, msg: None if ok else self.failed_start(msg))
                self.get_logger().info('start: moved %.3f rad, at_rest %s, trace (t, moved, image) %s' % (moved, at_rest, list(self.trace)[-12:]))
                self.suspect = None
                self.cue(None, 'recording')
                self.go('RECORDING')
            elif not self.sim and self.changed > self.armed_frac and self.suspect is None:
                self.suspect = now
            elif self.suspect is not None and now - self.suspect > self.suspect_s:
                self.suspect = None
                self.get_logger().info('disarm trace (t, moved, image) %s' % list(self.trace)[-25:])
                self.cue(None, 'wait')
                self.go('WAIT', 'overhead image changed while armed and the leader did not move')
        elif self.state == 'RECORDING':
            age = now - self.t_state
            self.left_rest = self.left_rest or not at_rest
            if not self.left_rest:      # started on a small movement: an episode only once the leader is clear of rest
                if age > self.false_start_s:
                    self.call('discard')
                    self.go('WAIT', 'false start: the leader never left rest')
            elif age > self.max_episode_s:
                self.finish(False, 'longer than %.0f s' % self.max_episode_s)
            elif at_rest and now - self.rest_since >= self.settle_s:
                if age < self.min_episode_s:
                    self.finish(False, 'only %.1f s' % age)
                else:
                    on_table, in_bowl = self.look()
                    ok = (not on_table) and (in_bowl - self.in_bowl0 >= (self.min_gain_px if not self.sim else 1)) if self.check else True
                    self.finish(ok, '' if ok else 'block %s, bowl blob %d -> %d px' % ('still on the table' if on_table else 'not seen', self.in_bowl0, in_bowl))

    def failed_start(self, msg):
        self.get_logger().warning('recorder did not start: ' + msg)
        self.cue(None, 'recorder error')
        if self.state == 'RECORDING':
            self.go('WAIT', 'recorder did not start')

    def finish(self, ok, why):
        if ok:
            def saved(success, msg):
                if success:
                    self.saved += 1
                    self.cue(None, ('saved %d of %d' % (self.saved, self.target)) if self.target else 'saved %d' % self.saved,
                             'all done' if self.saved == self.target else 'reset the block')
                else:
                    self.discarded += 1
                    self.cue(None, 'discarded', 'reset the block')
                self.get_logger().info('recorder: ' + msg)
            self.call('save', saved)
        else:
            self.discarded += 1
            self.call('discard')
            self.cue(None, 'not in the bowl' if why.startswith('block') else None, 'discarded', 'reset the block')
        if self.sim and self.sim_reset and self.reset_cli.service_is_ready():
            self.reset_cli.call_async(Trigger.Request())
        self.still_since = None
        self.last_look = time.monotonic() + self.rearm_s - 0.5      # let the scene (and a sim reset) settle before looking again
        self.go('WAIT', ('saved' if ok else 'discarded: ' + why))


def main(args=None):
    rclpy.init(args=args)
    node = AutoEpisode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node(); rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
