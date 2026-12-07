#!/usr/bin/env python3
"""Record teleoperation episodes straight into a LeRobot v3 dataset, from the topic contract.

It does not know whether MuJoCo or the real arm is behind the topics. At `fps` it takes the
latest sample of each input (counting frames where one is older than `late_after`, dropping the
frame if one is older than `max_age`) and hands the frame to lerobot's LeRobotDataset. Joint
state and action are stored as the radians carried on the topics (the model's joint convention):
ACT normalises from the dataset statistics itself, so no unit conversion happens here. One keypress or service call starts an episode, another
saves or discards it, and `finish` closes the dataset so it can be loaded and trained on.

    # real arm (dual_arm.launch.py drive:=true and cameras.launch.py running, teleop_real.launch.py relaying)
    tools/record.sh real "Pick up the Duplo block and place it in the bowl"
    # sim (so100_sim sim.launch.py teleop:=true running)
    tools/record.sh sim  "Pick up the Duplo block and place it in the bowl"

Keys (in the terminal running it):  SPACE start / save the episode,  d discard it,  q finish.
Services: /recorder/start, /recorder/save, /recorder/discard, /recorder/finish (std_srvs/Trigger).

Runs under the venv python (lerobot, numpy): tools/record.sh does that. Output lands in
$HF_LEROBOT_HOME/<repo_id> (default ~/.cache/huggingface/lerobot/<repo_id>), which is where the
thesis trainer looks when given the repo id, no upload needed.

Dataset layout: observation.state (6, normalised), action (6, normalised, the commanded target:
the leader's pose in teleop), observation.images.<camera> (480x640x3 video) per camera, task
string; plus meta/episode_scenes.json with the target point per episode if /target_point was
published (0-indexed, as PickupCoordinateDataset expects).
"""
import datetime
import json
import os
import select
import sys
import termios
import threading
import time
import tty

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import Trigger

from so100_lerobot.units import FEATURE_NAMES, ordered_positions


class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.repo_id = self.declare_parameter('repo_id', 'danbhf/so100_real_' + stamp).value
        self.root = self.declare_parameter('root', '').value or None
        self.task = self.declare_parameter('task', 'Pick up the Duplo block and place it in the bowl').value
        self.fps = int(self.declare_parameter('fps', 30).value)
        self.robot_type = self.declare_parameter('robot_type', 'so100_follower').value
        self.state_topic = self.declare_parameter('state_topic', '/follower/joint_states').value
        self.action_topic = self.declare_parameter('action_topic', '/follower/joint_command').value
        # "dataset key:topic" per camera; the key becomes observation.images.<key>
        self.camera_specs = self.declare_parameter(
            'cameras', ['overhead_cam:/overhead_cam/image_raw', 'wrist_cam:/wrist_cam/image_raw']).value
        self.target_topic = self.declare_parameter('target_topic', '/target_point').value
        # An input older than `late_after` is used anyway but counted (the policy will see the same
        # lag at inference); older than `max_age` and the frame is dropped.
        self.late_after = float(self.declare_parameter('late_after', 0.05).value)
        self.max_age = float(self.declare_parameter('max_age', 0.2).value)
        self.use_keys = bool(self.declare_parameter('keys', True).value)
        self.resume = bool(self.declare_parameter('resume', False).value)
        self.image_writer_threads = int(self.declare_parameter('image_writer_threads', 4).value)
        self.max_episode_s = float(self.declare_parameter('max_episode_s', 0.0).value)
        # Seconds of frames kept while idle and put at the head of the next episode: lets a caller
        # start the episode when the arm first moves and still have the stationary lead-in
        # (auto_episode_node). 0: off.
        self.preroll_s = float(self.declare_parameter('preroll_s', 0.0).value)
        self.pre = []

        self.cameras = {}
        for spec in self.camera_specs:
            key, topic = spec.split(':', 1)
            self.cameras[key] = topic
        self.latest = {}          # name -> (msg, wall time received)
        self.lock = threading.Lock()
        reliable = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(JointState, self.state_topic, lambda m: self._got('state', m), reliable)
        self.create_subscription(JointState, self.action_topic, lambda m: self._got('action', m), reliable)
        for key, topic in self.cameras.items():
            self.create_subscription(Image, topic, lambda m, k=key: self._got(k, m), qos_profile_sensor_data)
        self.create_subscription(PointStamped, self.target_topic, lambda m: self._got('target', m), latched)
        for name, fn in (('start', self.srv_start), ('save', self.srv_save), ('discard', self.srv_discard),
                         ('finish', self.srv_finish), ('status', self.srv_status)):
            self.create_service(Trigger, '/recorder/' + name, fn)

        self.dataset = None
        self.recording = False
        self.episode_frames = 0
        self.episode_dropped = 0
        self.episode_late = 0
        self.episode_t0 = 0.0
        self.saved = 0
        self.scenes = {}
        self.finished = False
        self.saver = None          # thread encoding the last episode's videos
        self.pending_start = False
        self.timer = self.create_timer(1.0 / self.fps, self.tick)
        self.status_timer = self.create_timer(1.0, self.status)
        self.get_logger().info('recorder: state %s, action %s, cameras %s -> dataset %s (%s)'
                               % (self.state_topic, self.action_topic, self.cameras, self.repo_id, self.root or 'HF_LEROBOT_HOME'))
        if self.use_keys:
            threading.Thread(target=self.key_loop, daemon=True).start()
            print('\nkeys: SPACE start / save the episode   d discard   q finish and close the dataset\n', flush=True)

    # ---- inputs -------------------------------------------------------------------------------
    def _got(self, name, msg):
        with self.lock:
            self.latest[name] = (msg, time.monotonic())

    def inputs(self):
        """(latest sample of every input, oldest age in s), or (None, reason) if one is missing or too old."""
        now = time.monotonic()
        with self.lock:
            snap = dict(self.latest)
        needed = ['state', 'action'] + list(self.cameras)
        oldest = 0.0
        for name in needed:
            if name not in snap:
                return None, 'no %s yet' % name
            age = now - snap[name][1]
            if age > self.max_age:
                return None, '%s stale (%.0f ms)' % (name, age * 1e3)
            oldest = max(oldest, age)
        return snap, oldest

    # ---- dataset --------------------------------------------------------------------------------
    def open_dataset(self, snap):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.utils import hw_to_dataset_features
        hw = {n: float for n in FEATURE_NAMES}
        for key in self.cameras:
            img = snap[key][0]
            hw[key] = (img.height, img.width, 3)
        features = {**hw_to_dataset_features({n: float for n in FEATURE_NAMES}, 'action'),
                    **hw_to_dataset_features(hw, 'observation')}
        if self.resume:
            self.dataset = LeRobotDataset(self.repo_id, root=self.root)
            if self.image_writer_threads:
                self.dataset.start_image_writer(num_threads=self.image_writer_threads)
            self.saved = self.dataset.meta.total_episodes
            scenes_path = self.dataset.root / 'meta' / 'episode_scenes.json'
            if scenes_path.exists():
                self.scenes = json.load(open(scenes_path))
            self.get_logger().info('resuming %s at episode %d' % (self.dataset.root, self.saved))
        else:
            self.dataset = LeRobotDataset.create(self.repo_id, self.fps, features, root=self.root,
                                                 robot_type=self.robot_type, use_videos=True,
                                                 image_writer_threads=self.image_writer_threads)
            self.get_logger().info('created %s' % self.dataset.root)

    @staticmethod
    def to_rgb(img):
        a = np.frombuffer(bytes(img.data), np.uint8)
        if img.encoding in ('rgb8', 'bgr8'):
            a = a.reshape(img.height, img.width, 3)
            return a[:, :, ::-1].copy() if img.encoding == 'bgr8' else a.copy()
        if img.encoding == 'mono8':
            return np.repeat(a.reshape(img.height, img.width, 1), 3, axis=2)
        raise ValueError('unsupported image encoding ' + img.encoding)

    # ---- the 30 Hz loop -------------------------------------------------------------------------
    def tick(self):
        if self.finished:
            return
        if self.saver is not None and not self.saver.is_alive():
            self.saver.join(); self.saver = None
            self.get_logger().info(self.save_result)
            if self.pending_start:
                self.pending_start = False
                self._report(*self.start())
        if not self.recording and not (self.preroll_s > 0 and self.dataset is not None):
            return
        snap, why = self.inputs()
        if snap is None:
            if not self.recording:
                return
            self.episode_dropped += 1
            if self.episode_dropped in (1, 10, 100) or self.episode_dropped % 300 == 0:
                self.get_logger().warning('frame dropped: %s (%d so far this episode)' % (why, self.episode_dropped))
            return
        if why > self.late_after and self.recording:
            self.episode_late += 1
        q_state = ordered_positions(snap['state'][0]); q_action = ordered_positions(snap['action'][0])
        if q_state is None or q_action is None:
            self.episode_dropped += int(self.recording)
            return
        frame = {'observation.state': q_state.astype(np.float32),
                 'action': q_action.astype(np.float32), 'task': self.task}
        for key in self.cameras:
            frame['observation.images.' + key] = self.to_rgb(snap[key][0])
        if not self.recording:      # idle: keep the last preroll_s (everything, while a start waits for the encoder)
            self.pre.append(frame)
            if not self.pending_start:
                del self.pre[:-max(1, int(self.preroll_s * self.fps))]
            return
        self.dataset.add_frame(frame)
        self.episode_frames += 1
        if self.max_episode_s and time.monotonic() - self.episode_t0 > self.max_episode_s:
            self.get_logger().warning('episode hit max_episode_s: saving')
            self.save()

    # ---- episode control ------------------------------------------------------------------------
    def srv_status(self, request, response):
        """'recording episode N' | 'encoding' | 'idle, N saved' | 'finished', for scripted callers that
        queued a start while the previous episode was still encoding."""
        response.success = True
        if self.finished:
            response.message = 'finished'
        elif self.recording:
            response.message = 'recording episode %d' % self.saved
        elif self.saver is not None:
            response.message = 'encoding'
        else:
            response.message = 'idle, %d saved' % self.saved
        return response

    def start(self):
        if self.finished:
            return False, 'dataset already finished'
        if self.recording:
            return False, 'already recording'
        if self.saver is not None:
            self.pending_start = True
            return True, 'still encoding the last episode: will start as soon as it is done'
        snap, why = self.inputs()
        if snap is None:
            return False, 'cannot start: ' + why
        if self.dataset is None:
            self.open_dataset(snap)       # takes a second or two: done here, not inside the 30 Hz tick
        self.recording, self.episode_frames, self.episode_dropped, self.episode_late = True, 0, 0, 0
        for f in self.pre:
            self.dataset.add_frame(f)
        self.episode_frames = len(self.pre)
        self.pre = []
        self.episode_t0 = time.monotonic()
        return True, 'recording episode %d' % self.saved

    def save(self):
        if not self.recording:
            if self.pending_start:      # the episode ended before the previous one finished encoding
                self.pending_start = False; self.pre = []
                return False, 'episode lost: the previous one was still encoding'
            return False, 'not recording'
        self.recording = False
        if self.dataset is None or self.episode_frames < self.fps:
            if self.dataset is not None:
                self.dataset.clear_episode_buffer()
            return False, 'episode too short (%d frames), discarded' % self.episode_frames
        with self.lock:
            target = self.latest.get('target')
        index, frames, dropped, late = self.saved, self.episode_frames, self.episode_dropped, self.episode_late
        self.saved += 1

        def work():
            # parallel_encoding forks the process, which deadlocks under rclpy's threads: encode in-process,
            # but in this thread so the executor keeps serving topics and keys meanwhile
            self.dataset.save_episode(parallel_encoding=False)
            if target is not None:
                pt = target[0].point
                self.scenes[str(index)] = {'x': pt.x, 'y': pt.y, 'z': pt.z}
                with open(self.dataset.root / 'meta' / 'episode_scenes.json', 'w') as f:
                    json.dump(self.scenes, f, indent=2)
            self.save_result = 'saved episode %d: %d frames (%.1f s), %d dropped, %d late (>%.0f ms)' % (
                index, frames, frames / self.fps, dropped, late, self.late_after * 1e3)
        self.saver = threading.Thread(target=work, daemon=True)
        self.saver.start()
        return True, 'episode %d: %d frames, encoding in the background' % (index, frames)

    def discard(self):
        if not self.recording:
            if self.pending_start:
                self.pending_start = False; self.pre = []
                return True, 'discarded (start was still pending)'
            return False, 'not recording'
        self.recording = False
        if self.dataset is not None:
            self.dataset.clear_episode_buffer()
        return True, 'discarded (%d frames)' % self.episode_frames

    def finish(self):
        if self.finished:
            return False, 'already finished'
        if self.recording:
            self.discard()
        if self.saver is not None:
            self.saver.join()
            self.saver = None
        self.finished = True
        if self.dataset is None:
            return True, 'nothing recorded, no dataset written'
        self.dataset.stop_image_writer()      # its threads are not daemons: without this the process never exits
        self.dataset.finalize()
        root = self.dataset.root
        msg = ('finished: %d episodes in %s\n  train:  cd ~/git/ros-so100 && ~/venvs/so100/bin/python '
               'tools/training/train_act.py %s' % (self.saved, root, self.repo_id))
        return True, msg

    def _report(self, ok, msg):
        if ok:
            self.get_logger().info(msg)
        else:
            self.get_logger().warning(msg)
        return ok, msg

    def srv_start(self, req, res):
        res.success, res.message = self._report(*self.start()); return res

    def srv_save(self, req, res):
        res.success, res.message = self._report(*self.save()); return res

    def srv_discard(self, req, res):
        res.success, res.message = self._report(*self.discard()); return res

    def srv_finish(self, req, res):
        res.success, res.message = self._report(*self.finish()); return res

    def status(self):
        if self.finished:
            return
        snap, why = self.inputs()
        if snap is not None and self.dataset is None and not self.recording:
            self.open_dataset(snap)       # while idle, so the first episode does not pay the second it takes
        state = ('REC ep %d: %d frames, %d dropped, %d late' % (self.saved, self.episode_frames, self.episode_dropped, self.episode_late)
                 if self.recording else ('encoding episode %d...' % (self.saved - 1) if self.saver is not None
                                         else 'idle, %d episodes saved' % self.saved))
        inputs = ('ok, oldest %.0f ms' % (why * 1e3)) if snap else why
        print('\r%-64s inputs: %-28s' % (state, inputs), end='', flush=True)

    def key_loop(self):
        fd = sys.stdin.fileno()
        try:
            old = termios.tcgetattr(fd)
        except termios.error:
            self.get_logger().warning('no tty: keys disabled, use the /recorder/* services')
            return
        try:
            tty.setcbreak(fd)
            while rclpy.ok() and not self.finished:
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    ch = sys.stdin.read(1)
                    if ch == ' ':
                        self._report(*(self.save() if self.recording else self.start()))
                    elif ch == 'd':
                        self._report(*self.discard())
                    elif ch == 'q':
                        self._report(*self.finish())
                    print()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main(args=None):
    rclpy.init(args=args)
    node = Recorder()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.finish()
    finally:
        if not node.finished:
            node.finish()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
