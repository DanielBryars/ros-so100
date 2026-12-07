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
cd ~/git/ros-so100
~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --steps 50000
```

`tools/training/train_act.py` is this repo's own vanilla ACT trainer: plain lerobot
(`LeRobotDataset` → `ACTPolicy`, lerobot's mean/std processors doing the normalisation from the
dataset statistics), with the thesis baseline's hyperparameters (AdamW 1e-5, weight decay 1e-4,
cosine schedule, grad clip 10, chunk 100, batch 8) so runs are comparable to the IJCNN vanilla
numbers. Output goes to `outputs/train/<dataset>_<timestamp>/` (git-ignored): `checkpoint_<step>/`
every `--save_freq` steps and `final/`, each loadable with `ACTPolicy.from_pretrained` and carrying
the saved processors, `training_state.pt` and a `training_metadata.json` that records the dataset,
cameras, units (radians), the scene and URDF paths, this repo's commit and the command line.
`--cameras overhead_cam` trains on a subset; `--resume <output dir>` continues a run.

The thesis repo (`lerobot-thesis`) is no longer needed for anything here: its trainer, scene
copy and `lerobot_robot_sim` plugin stayed behind, and the vACT+ variants will be ported into
this trainer when the vanilla baseline is working. Smoke-tested 1 Dec 2026: 30 steps on the
two-episode sim recording, resume to 40, checkpoint reloads and predicts.

Reloading: `tools/training/check_checkpoint.py <checkpoint>` prints recorded state, recorded
action and predicted action in radians for a few dataset frames. It loads through
`tools/training/act_io.py`, which the policy node will share: lerobot's own
`ACTPolicy.from_pretrained(path)` fails on Python 3.14 (its draccus config parser builds an
argparse parser that 3.14 rejects, "str | None is not callable", with draccus 0.10.0 and 0.11.6
alike), so `act_io` decodes `config.json` directly and passes the config in. The venv needed two
other changes for Python 3.14: `dill` 0.4.1 and `datasets` 4.8.5 (the `datasets` 4.1
pickler broke on 3.14; the 5.x line pulls in a `huggingface-hub` that `transformers` rejects).

## Services

`/recorder/start`, `/recorder/save`, `/recorder/discard`, `/recorder/finish`, `/recorder/status`
(`std_srvs/Trigger`), for scripted recording: the scripted expert ([expert.md](expert.md)) drives
them; `status` answers `recording episode N` / `encoding` / `idle, N saved` / `finished`, so a caller
whose start was queued behind encoding knows when to move. Parameters: `repo_id`, `root`,
`task`, `fps`, `robot_type`, `state_topic`, `action_topic`, `cameras` (list of `key:topic`),
`target_topic`, `late_after`, `max_age`, `keys`, `resume`, `max_episode_s`, `image_writer_threads`.

## Running a checkpoint on the arm (`so100_lerobot/policy_node.py`)

```bash
tools/policy.sh real outputs/train/<run>/final -p dry_run:=true   # predicts from the live cameras and state, publishes /policy/action, commands nothing
tools/policy.sh real outputs/train/<run>/final                    # drives the follower
tools/policy.sh sim  outputs/train/<run>/final                    # same against so100_sim
```

The node loads the checkpoint with `tools/training/act_io.py`, subscribes to the cameras named in
the checkpoint's `training_metadata.json` (RGB, as recorded) and the follower's joint states
(radians, recorded order), and once per tick (30 Hz) asks the policy for the next action from its
chunk queue (`n_action_steps` actions per chunk, then a new inference; the parameter of that name
overrides the checkpoint's, smaller replans more often). Output is joint positions in radians on
the follower's command topic. Safety: the first command is approached by interpolating from the
arm's current pose over `ramp_steps` ticks, then each joint moves at most `max_step` rad per tick
(0.05, i.e. 1.5 rad/s, above the driver's own 0.5 rad/s cap), the run stops after `max_steps` ticks
or on `/policy/stop` and holds; `/policy/start` runs again; `/policy/status` says what it is doing;
`/policy/action` carries the clamped command in `position` and the raw prediction in `velocity`.
Inputs older than `stale` (0.5 s) pause it. First inference costs ~300 ms (CUDA warm-up), then a
queue pop is ~4 ms. Verified 3 Dec 2026: dry run on the real cameras (the 10-episode smoke
checkpoint predicts "open the gripper, start lowering the shoulder" from home, which is how every
episode starts) and closed loop in the sim (the sim arm tracks the commands to 0.02 rad).

## Where to train

| machine | setup | speed (ACT, batch 8, two 640x480 cameras) |
|---|---|---|
| Linux desktop, RTX 3080 Ti | `~/venvs/so100` (Python 3.14, lerobot 0.4.3 from `~/git/lerobot`, torchcodec) | 6.8 it/s, 80k steps in 3.3 h |
| this Windows machine, RTX 5090 | `.venv-train` (uv, Python 3.13, torch 2.7.1 cu128, lerobot 0.4.3, PyAV decoding: no torchcodec wheel for Windows) | 10-11 it/s with 4-12 workers; decode-bound |
| Modal | `tools/training/modal_train.py` (image pinned like the desktop; GPU per run via `SO100_MODAL_GPU`) | depends on the GPU; decode-bound, so `--workers` matters |

Windows venv, once: `uv venv .venv-train --python 3.13`, then `uv pip install --python .venv-train/Scripts/python.exe
"lerobot==0.4.3" "draccus==0.10.0" av opencv-python modal`, then `uv pip install --python ... --reinstall
"torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128` (lerobot's
resolver replaces the CUDA torch with a CPU one, so torch goes last). Datasets live in
`%USERPROFILE%\.cache\huggingface\lerobot`, copied from the desktop with scp. Train with
`.venv-train\Scripts\python.exe tools\training\train_act.py <repo[,repo]> ...`; checkpoints copy
back to the desktop for the policy node.

Modal: `modal setup` once (browser), `python tools/training/modal_train.py upload <repo...>` puts
datasets on the `so100-train` volume, `modal run tools/training/modal_train.py --dataset <repo[,repo]>
--steps 80000` trains (`--detach` to leave it; `modal app logs so100-train`), `python
tools/training/modal_train.py download <run>` fetches the checkpoints into `outputs/train/`.

## Watching a run: TensorBoard and the held-out loss

`train_act.py` writes TensorBoard event files to `<output_dir>/tb` (`--no_tensorboard` to skip) and
holds out every 10th episode of each dataset (`--val_every`, 0 trains on everything). Every
`--val_freq` steps (2000) it scores `--val_samples` (512) held-out frames, the same ones each time,
in eval mode with the latent at the prior mean, i.e. as the policy is deployed.

    .venv-train/Scripts/tensorboard.exe --logdir outputs/train            # http://localhost:6006
    ~/venvs/so100/bin/tensorboard --logdir outputs/train --bind_all       # desktop: http://192.168.1.73:6006

| tag | meaning |
|---|---|
| `train/loss`, `train/l1`, `train/kl` | training loss (L1 + 10 x KL, normalised action units) and its parts, mean over `--log_freq` steps |
| `train/grad_norm`, `train/lr` | gradient norm before clipping at 10; learning rate |
| `val/l1` | held-out L1 with the training loss's formula (padded steps count as zero) |
| `val/error_deg`, `val_joint_deg/<joint>` | held-out mean absolute action error in degrees over real (unpadded) steps, overall and per joint |
| `perf/samples_per_s` | training throughput (validation time excluded) |

The held-out episodes are listed in `training_metadata.json` (`val_episodes`). Normalisation
statistics still include them. Runs before 4 Dec 2026 (T1, T2) trained on every episode and have
only the printed log.

## First trained policy (3 Dec 2026, evening)

`outputs/train/so100_real_expert_v0_plus3_20261203_171318/final` on the desktop: ACT, 80k steps,
batch 8, on the four real expert datasets (62 episodes, 56213 frames), 3.3 h on the 3080 Ti,
best loss 0.0284. `check_checkpoint.py` on recorded frames: 0.02-0.07 rad from the recorded
actions, including the closed gripper during the carry. Dry run on the live cameras from home:
"open to 0.64, lower the shoulder", as the episodes start. Not yet run closed loop on the real arm.

## Hands-free recording (auto episodes)

`tools/record_auto.sh real|sim [repo_id]` starts the recorder and `auto_episode_node`, which cuts
continuous teleoperation into episodes so nobody touches a keyboard:

1. Leave the leader at its rest pose while the script starts (the pose is learned from the first
   2 s it holds still; or pass `-p "rest_pose:=[...]"`).
2. Put the block on the table and take the hand out of the overhead camera's view. After 1 s of a
   still image with a block on the table a short sound says "ready".
3. Pick and place with the leader, then bring it back to rest. The episode starts 1 s before the
   leader left the rest pose (recorder `preroll_s`) and ends after 0.7 s back at rest.
4. Block in the bowl: saved, a chime and the spoken episode count. Otherwise discarded with the
   error sound (also for episodes under 3 s or over 90 s). Ctrl-C closes the dataset.

Real: block and bowl come from the expert's overhead detector, so a block left within 13 cm of
the bowl's centre is not seen and the node never says "ready". Sim: ground truth, and the block is
re-placed by `/sim/reset` after each episode. Parameters: `rest_tol`, `still_s`, `still_frac`,
`settle_s`, `min_episode_s`, `max_episode_s`, `rearm_s`, `check:=false` (save everything),
`sounds:=false`. State is on `/auto_episode/status`.

Tested 7 Dec 2026 in the sim with the scripted expert as the operator (3 of 3 picks saved, its
wrist-look excursions discarded). Not yet tested on the real arm or with a person on the leader:
the stillness threshold and the sounds are untried there.
