# Recording episodes (teleop → LeRobot dataset)

The recorder (`so100_lerobot/recorder_node.py`) writes a LeRobot v3 dataset straight from the
topic contract, so the same command records the real arm or the MuJoCo backend. Datasets land
in `~/.cache/huggingface/lerobot/<repo_id>` on the desktop, which is where the thesis trainer
looks when given the repo id. Nothing is uploaded.

## Real arm, step by step (desktop `danb-ubuntu`)

Terminal 1, the backend, usually already running:

```bash
source /opt/ros/lyrical/setup.bash && source ~/git/ros-so100/ros2_ws/install/setup.bash
ros2 launch so100_telemetry dual_arm.launch.py drive:=true     # both drivers
ros2 launch so100_telemetry cameras.launch.py                   # overhead + follower wrist camera
```

Terminal 2, teleop. Bring the leader roughly to the follower's pose first: when torque comes
on the follower moves towards the leader at up to 0.5 rad/s.

```bash
ros2 launch so100_lerobot teleop_real.launch.py       # relay leader -> follower, torque on after 2 s
```

Terminal 3, the recorder, with the task text the dataset will carry:

```bash
cd ~/git/ros-so100
tools/record.sh real "Pick up the Duplo block and place it in the bowl"            # repo id auto: danbhf/so100_real_<date_time>
tools/record.sh real "Pick up the Duplo block and place it in the bowl" danbhf/so100_pickplace_v1
```

Keys in that terminal: **SPACE** starts an episode and, pressed again, saves it; **d** discards
the one in progress; **q** finishes and closes the dataset (do this before Ctrl-C, or the parquet
footers are not written and the dataset will not load). The status line shows frames, dropped
frames and "late" frames, and the age of the oldest input. Saving encodes the two videos in the
background, about half the episode's length in seconds; a SPACE pressed meanwhile is queued and
the next episode starts the moment encoding finishes.

Recording discipline that the thesis pipeline assumes: start each episode from the same home
pose, keep the hands out of the cameras, one task per dataset, 3 to 10 s episodes. Episodes
shorter than a second are refused.

To stop: `q` in the recorder, Ctrl-C the teleop launch (the follower keeps holding), park the
follower by hand-guiding it with the leader, then
`ros2 service call /follower/enable std_srvs/srv/SetBool "{data: false}"`.

Resume an existing dataset with more episodes: `tools/record.sh real "<task>" <repo_id> -p resume:=true`.

## Sim backend

```bash
export DISPLAY=:0 XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1)        MUJOCO_GL=glx __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
ros2 launch so100_sim sim.launch.py teleop:=true    # add vr:=true for the headset
tools/record.sh sim "Pick up the Duplo block and place it in the bowl"
```

(The sim node's renderer fails to open an EGL device display when started this way, although
a bare MuJoCo renderer with `MUJOCO_GL=egl` works in the same environment; GLX through PRIME
offload works, at about 22 image frames per second. Not yet understood.)

Same recorder, topics `/joint_states`, `/joint_command`, `/overhead_cam/image_rect`,
`/wrist_cam/image_rect`.

## What goes into the dataset

| Key | Content |
|---|---|
| `observation.state` (6) | follower joint positions in radians, the model's joint convention (zero = the jig pose), order `so100_lerobot/units.py: JOINTS` |
| `action` (6) | the commanded target, i.e. the leader's pose in teleop, radians |
| `observation.images.overhead_cam`, `.wrist_cam` | 640×480 rgb, encoded to video by lerobot |
| `task` | the string given on the command line |
| `meta/episode_scenes.json` | per-episode `{x, y, z}` of `/target_point` if a target node was publishing (0-indexed); absent otherwise |

Frames are taken at 30 Hz wall clock from the latest sample of each input. An input older than
50 ms is still used but counted as "late" (the policy will see the same lag at inference); older
than 200 ms and the frame is dropped and counted. Measured on 1 Dec 2026: joint states arrive at
30 Hz with a rare 0.3 s gap, the two USB cameras at about 26.5 Hz with 1 % of gaps over 100 ms,
so expect a few percent late frames and almost no drops.

Units: radians, unchanged from the topics (decided 1 Dec 2026). ACT normalises state and action
from the dataset's own mean and standard deviation, so scaling to the thesis's −100..100 range
first bought nothing and tied the data to one set of joint limits. Datasets produced by the thesis
repo's `lerobot_robot_sim` are in that normalised convention and need converting
(`so100_lerobot.units.normalized_to_radians`, with the thesis's own wrist-roll limits) before
they can be mixed with recordings made here.

## Training (desktop, `~/venvs/so100`)

```bash
cd ~/git/lerobot-thesis
~/venvs/so100/bin/python scripts/training/train_act.py danbhf/so100_pickplace_v1 --no_wandb --steps 50000
```

Smoke-tested on 1 Dec 2026 with a two-episode static recording: dataset loads, 30 training
steps run on the GPU, checkpoint and `training_metadata.json` written. The sim backend was
recorded the same way (two episodes). Note that the thesis repo still carries its own copy of
the old `so101_with_wrist_cam.xml` scene and the old wrist-roll limits: its trainer writes that
scene name and those camera poses into `training_metadata.json`, and its sim evaluation would
use them. Pointing the thesis repo at this repo's scene and units is the next piece of work. The venv needed two
changes for Python 3.14 that evening: `dill` 0.4.1 and `datasets` 4.8.5 (the `datasets` 4.1
pickler broke on 3.14; the 5.x line pulls in a `huggingface-hub` that `transformers` rejects).

## Services

`/recorder/start`, `/recorder/save`, `/recorder/discard`, `/recorder/finish` (`std_srvs/Trigger`),
for scripted recording, e.g. from a sim task-completion detector. Parameters: `repo_id`, `root`,
`task`, `fps`, `robot_type`, `state_topic`, `action_topic`, `cameras` (list of `key:topic`),
`target_topic`, `late_after`, `max_age`, `keys`, `resume`, `max_episode_s`, `image_writer_threads`.
