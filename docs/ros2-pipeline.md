# ROS2 pipeline design (Phase 0)

Status: **proposal, 2026-11-15** — not yet reviewed. Task list: [ijcnn-2027-tasks.md](ijcnn-2027-tasks.md).

The point of the pipeline is one thing: the policy, the recorder and the coord source talk
to a set of topics and cannot tell whether MuJoCo or the real arm is behind them. Everything
below is in service of that, and anything that does not help sim→real transfer is left out
(no ros2_control, no MoveIt, no custom message types).

## What the thesis code already fixes

Facts the design has to fit (from `lerobot-thesis`; file references in the survey notes at
the end):

| | Thesis convention |
|---|---|
| Dataset | LeRobot v3, 30 fps, `observation.state` (6), `action` (6), `observation.images.wrist_cam` and `.overhead_cam` at 640x480 |
| Units | thesis: normalised, joints −100..100, gripper 0..100, mapped linearly onto the sim joint limits. Here: radians (decision 1, revised 1 Dec 2026) |
| Action | absolute joint position targets (the leader arm's pose) |
| Coord | world XY of the target block in the robot base frame (metres), normalised with fixed bounds X (0.10, 0.38), Y (−0.28, 0.27); constant per episode; injected as `observation.environment_state` from `meta/episode_scenes.json` |
| Policy | ACT, chunk 100, executed open-loop by default; ViT resizes to 224 internally |
| Real cameras | no intrinsics exist yet; the coord came from a 6-point pixel→world homography |

Three things in the old path that the new one should not inherit:

1. **Time base.** Recording stepped 20 ms of physics per frame but ran and labelled frames at
   33 ms, so sim dynamics were 0.6x real time. A real arm cannot do that.
2. **Gripper zero.** Real calibration puts gripper 0 at the zero pose (0 rad); sim puts 0 at
   −0.175 rad. About 10° of disagreement hidden inside "normalised" units.
3. **Camera geometry.** Sim used nominal `fovy`; real used whatever the webcam gave.

## Decisions

**1. Radians everywhere: on the wire, in the dataset, in and out of the policy.** Topics carry
calibrated radians in the MuJoCo joint convention, with the LeRobot joint names
(`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), and the
recorder stores them unchanged. (Revised 1 Dec 2026: the first version converted to the thesis's
normalised units in the recorder so the thesis trainer ran unmodified. ACT normalises from the
dataset statistics itself, so that step changed nothing the network saw and only tied recordings
to one set of joint limits; Daniel asked for radians.) Thesis sim datasets are converted on the
way in, with `so100_lerobot.units`. This makes the gripper-zero mismatch impossible to hide:
each backend has to say where its zero is in radians.

**2. Real time everywhere, 30 Hz control.** The sim steps physics against the wall clock (as
the VR port now does) and a control tick is 1/30 s in both worlds. No `use_sim_time`. Old
checkpoints were trained on the 0.6x dynamics, so they are a smoke test for the plumbing, not
a baseline; Phase 2 re-records anyway.

**3. Rectified pinhole images are the camera contract.** The policy consumes
`image_rect` + `camera_info`. Real: `v4l2_camera` → `image_proc` rectify. Sim: MuJoCo cameras
built from the real rectified K (`focalpixel` / `principalpixel`), published as already
rectified. Geometry then matches by construction and the remaining gap is appearance.

**4. The coord is a `PointStamped` in the base frame, from one node in both worlds.** A click
on the overhead `image_rect` is unprojected with `camera_info` and the camera→base transform
onto the table plane. In sim the same node runs against the sim overhead image, and the sim
also publishes the ground-truth block position, so click error is measurable in sim before it
matters on the bench. The homography stays as a fallback.

**5. Record straight to a LeRobot dataset; bags are for debugging.** A recorder node samples
at 30 Hz and writes LeRobot v3 with the thesis feature keys, plus `meta/episode_scenes.json`
(0-indexed) so `PickupCoordinateDataset` works unchanged. Converting bags afterwards would
add a second place for sync bugs. `ros2 bag record` (mcap) can still run alongside on the
real arm when a failure needs replaying.

**6. The sim node hosts the VR renderer in-process.** The headset view needs the full MuJoCo
state (blocks, bowl), not just joint angles, so mirroring it into a second process buys
nothing. One loop, paced by the headset at 90 Hz when VR is on or a 90 Hz timer when it is
not: step physics, render VR eyes, and every third frame render the two policy cameras
(about 1 ms each) and publish.

**7. One machine if the bench allows it.** Recommended: plug the follower arm and both
cameras into the desktop, so images never cross the network. If the arm has to stay on the
laptop, see "Laptop split" below. The topic contract is the same either way.

*1 Dec 2026:* the recorder node exists (`so100_lerobot`, see [recording.md](recording.md)):
LeRobot v3 straight from the topics, same node for sim and real, state and action stored in
radians. Smoke-tested against both backends and the thesis
trainer. The real backend records raw camera images (the overhead has no measurable distortion;
the wrist camera's mild distortion is not yet rectified, contrary to decision 3).

## Topic contract

| Topic | Type | Rate | Publisher (sim / real) | Notes |
|---|---|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | 90 / ~100 Hz | sim node / follower driver | measured position, rad |
| `/joint_command` | `sensor_msgs/JointState` | 30 Hz policy, leader rate in teleop | policy node or leader driver | position targets, rad; exactly one publisher at a time |
| `/leader/joint_states` | `sensor_msgs/JointState` | ~100 Hz | leader driver | teleop source; remapped onto `/joint_command` |
| `/wrist_cam/image_rect`, `/overhead_cam/image_rect` | `sensor_msgs/Image` rgb8 640x480 | 30 Hz | sim node / `image_proc` | what the policy sees |
| `/wrist_cam/camera_info`, `/overhead_cam/camera_info` | `sensor_msgs/CameraInfo` | 30 Hz | sim node / camera driver | rectified K |
| `/target_point` | `geometry_msgs/PointStamped` (`base`) | latched | target node | the coord, metres |
| `/sim/target_truth` | `geometry_msgs/PointStamped` | latched | sim node only | ground truth, never read by the policy |
| `/tf_static` | | | launch file | `base` → `overhead_cam` extrinsics |

Services: `/sim/reset` (`std_srvs/Trigger`, re-randomises the block), `/follower/enable`
(`SetBool`, torque on/off), `/policy/enable` (`SetBool`), `/recorder/start|save|discard`
(`Trigger`).

QoS: images best-effort, depth 1. Joint topics reliable, depth 1. `/target_point` reliable +
transient-local so late joiners get it.

## Nodes

```
                 ┌────────────── backend (pick one) ──────────────┐
 leader driver ─▶│ sim node: MuJoCo + VR + 2 cameras              │─▶ /joint_states
   /joint_command│   or                                           │─▶ /*_cam/image_rect, camera_info
 policy node  ──▶│ follower driver + v4l2_camera x2 + image_proc  │
                 └────────────────────────────────────────────────┘
 target node (click on overhead) ─▶ /target_point ─▶ policy node, recorder node
 recorder node ◀─ everything above ─▶ LeRobot v3 dataset
```

- **Sim node** (`so100_sim`). As decision 6. Holds the last command if none arrives. Since
  8 Dec 2026 two things follow the real bench by default (`docs/experiments.md` E16, E17):
  - `max_velocity:=1.5 max_lag:=0.2`: `/joint_command` reaches `ctrl` through the real
    driver's setpoint limits (30 Hz, at most 1.5 rad/s, never more than 0.2 rad ahead of the
    measured joint). `max_velocity:=0 max_lag:=0` sends the command straight to `ctrl`.
  - `look:=bench`: the cameras render as the real ones see the bench (`so100_sim/look.py`):
    no lamp on the cameras, and behind the overhead
    camera a photo of the real empty bench (`scenes/looks/bench_overhead.png`, made by
    `tools/sim_plate.py`) with only the sim's arm and block drawn over it. The photo holds
    the bowl where it stood, (0.263, -0.175): move the sim's bowl and it is wrong.
    `look:=bench_dark` also darkens the wrist camera to the real one's tone (not the
    default: see E17). `look:=scene` renders the scene file as before; datasets `so100_sim_expert_v2`-`v4`
    and policies T1-T6 are from that rendering.
- **Follower driver** (extends `so100_telemetry`). Sync-reads all six servos, publishes
  calibrated radians, and accepts `/joint_command` behind safety limits: clamp to joint
  limits, cap the per-tick step, hold position if commands stop for 200 ms, torque only via
  the enable service. Counts→radians uses the existing calibration JSON (range centre and
  651.9 counts/rad). The same node in read-only mode is the leader driver.
- **Policy node** (`so100_lerobot`). 30 Hz timer: latest state + images + coord → the
  thesis `prepare_obs_for_policy` format → action chunk → `/joint_command`. Parameters for
  checkpoint, `n_action_steps` and temporal ensembling (100-step open loop is risky on
  hardware; 20–40 or ensembling is the likely real setting). Does nothing until enabled, and
  ramps from the current pose to the training home pose first.
- **Recorder node** (`so100_lerobot`). 30 Hz timer, takes the latest sample of each topic,
  refuses the frame (and counts it) if any input is older than 50 ms. `observation.state`
  from `/joint_states`, `action` from `/joint_command`, both in radians.
- **Target node**. Shows the overhead image, publishes the clicked point; in sim can instead
  forward ground truth.

Launch files: `sim.launch.py` and `real.launch.py` bring up a backend; `teleop.launch.py`,
`record.launch.py` and `policy.launch.py` are shared and never mention which.

The URDF in `so_arm_100_description` uses different joint names (`Shoulder_Rotation`, …).
RViz is not on the critical path, so the plan is a small relay or a renamed copy when it is
next needed, not a rework now.

## Message rates (the other open Phase 0 item)

Cameras 640x480 rgb8 at 30 fps, policy and recorder at 30 Hz, joint states at 90–100 Hz.
Raw images are 27.6 MB/s per camera: free on one machine, about 440 Mbit/s for two across a
network.

### Laptop split (only if the arm stays on the laptop)

The laptop (`danb-ux301la`, a Zenbook UX301LA) probably has no built-in Ethernet (not
checked: it was off when this was written), and raw images are not viable over Wi-Fi. Use `compressed_image_transport` (JPEG, ~5 MB/s for both cameras) and decode on the
desktop, and apply the same JPEG round-trip to the sim images so the policy sees the same
artefacts in training. A USB Ethernet adapter would make raw transport possible instead.

## Build order

1. **Sim node + leader teleop over ROS, in VR.** Needs the leader arm on the desktop.
2. **Recorder node** → a small dataset → train vanilla ACT → **policy node** closing the
   loop in sim. This proves the contract end to end without any real hardware.
3. **Follower driver + cameras**: intrinsics (ChArUco), overhead extrinsics, sim cameras
   rebuilt from the real K. Needs the follower arm and cameras.
4. Target node, then real deployment (the go/no-go).

## Answers to the open questions (2026-11-15)

- Both arms and all three cameras are plugged into the desktop, so decision 7 holds and the
  laptop split is not needed. The laptop is only a second RViz screen.
- The existing zero poses were checked in RViz against the SO-101 model
  (`dual_arm.launch.py`) and look right, so `leader_so100.json` / `follower_so100.json` are
  kept as they are. The ~10 degree gripper-zero difference between real and sim is still to
  be handled in the follower driver.
  *Update 24 Nov 2026:* both arms were re-zeroed in the printed v3 jig (wrist camera bracket
  off; `so100-calibration-jigs/README.md`, "Current calibration"): wrist flex was 5.5° (leader)
  and 7.2° (follower) out, the lift, elbow and roll 2 to 4°. `tools/calibration/jig_zero.py`
  does the re-zero; the driver now unwraps counts across the encoder seam in case a shifted
  range crosses it. *30 Nov 2026:* overhead camera to base redone on the new zeros, automated
  (silhouettes and twelve jaw-tip touches agree within 16 mm / 0.2°): camera at
  (0.287, −0.024, 0.742) m, 9.3° off vertical, in `config/overhead_cam_extrinsics.yaml`. *(9 Dec 2026: that pose was
  16 mm out in y, a principal-point sign error in the registration script; the touches had it
  right. Corrected pose (0.286, −0.011, 0.742) installed the same day, with the real principal point
  on the scene's camera: `docs/experiments.md` E21, `tools/calibration/check_scene_camera.py`.)* The
  scene's overhead camera pose and fovy (52°, RealSense is 42.6°) are still the old guesses.
  *Also 30 Nov 2026:* the sim scene is now `scenes/so100_with_wrist_cam.xml` (renamed from
  `so101_with_wrist_cam.xml`) and the URDF's meshes are the SO-100 parts (Phospho / MuJoCo
  Menagerie `trs_so_arm100`, in `so101_description/meshes/so100`). The kinematic chain, joint
  names, zero pose and limits are unchanged: the so101_new_calib chain was already the SO-100's
  to 0.1 mm, only the printed parts looked different. Silhouette overlap on the registration
  views went from 0.58 to 0.61 (chamfer 1.06 to 0.91 px). The description package and URDF keep
  their so101 names for now.
  *Later the same day:* the description package is `so100_description`, the URDF `so100.urdf`
  (robot name `so100`, jaw link `moving_jaw_link`), the SO-101 meshes are gone, and the scene's
  overhead camera has the measured pose and fovy 42.55°. The factory RealSense colour intrinsics
  were confirmed with a tape measure (board at 738 mm measured vs 741 mm from PnP); the ChArUco
  calibrations were wrong and the RealSense *depth* reads 4 % short (see the jig README).
  *Evening:* wrist camera pose hand-eye calibrated into the scene (`wrist_cam_mount`), gripper
  ranges set from the closed jaws, overhead lens distortion shown to be below 0.3 px everywhere
  (factory zero-distortion model kept). The hardware model is now complete for sim-to-real work;
  what remains is the pipeline and training.
- The overhead camera is the Nuroum V11. It is not in its final position yet, so overhead
  extrinsics wait; its crop/scale mode at 640x480 still decides K.

## Survey notes

Sources for the table above: `src/lerobot_robot_sim/__init__.py` (units, features, sim
stepping), `scripts/recording/record_sim_vr_pickplace.py` (record loop, dataset API),
`utils/training.py` (coord normalisation, `prepare_obs_for_policy`, eval),
`scripts/inference/deploy_real_robot.py` (real loop, home pose, safety ramp),
`calibration/` (motor calibration, homography, ChArUco board; no intrinsics),
`REAL_ROBOT_PLAN.md` and `corl_experiments/EXPERIMENTS_LOG.md` (failure modes). One thing to
check when datasets are reused: the log says the 220-episode set has 1-indexed
`episode_scenes`, which silently gives episode 0 a (0, 0) coord.

## References for camera calibration

Two talks Daniel attended that bear on finding where the cameras are relative to the arm
(build-order step 3). Both were identified by searching the conference programmes; confirm
they are the right ones.

- **"ROS 2 roboreg: marker-free hand-eye calibration"**, ROSCon UK 2026, Edinburgh, 23 October
  2026 (<https://roscon.org.uk/2026/>). Registers the camera to the arm with no calibration
  target: it uses the joint positions and the robot model to predict what the arm should look
  like in the image and solves for the camera pose that makes that match. Code believed to be
  <https://github.com/lbr-stack/roboreg> (not checked against the talk).
- **"AutoTrack: Smart, Easy and Automated Camera Tracking"**, Siemen Lens, Blender Conference
  2026, Amsterdam (<https://www.youtube.com/watch?v=zvnUGii2TIY>; add-on at
  <https://extensions.blender.org/add-ons/siemen-lens-blender-autotrack/>). Automatic feature
  tracking and camera solve from video, so 3D objects can be composited into the footage.
  Relevant to the moving wrist camera: a camera path solved from video, compared with the
  gripper path from the joint angles, gives the camera-to-gripper transform without a target.
