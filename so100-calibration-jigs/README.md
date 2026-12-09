# SO-100 homing and calibration jigs: briefing

Everything found on the bench (18–19 November 2026) that matters for designing a jig to
re-zero the two SO-100 arms. Written to be read cold in a separate CAD session.

## Why a jig

The overhead camera to arm base transform is stuck at 2–3 cm because the arm's joint zeros
are wrong by several degrees. Two independent methods (silhouette fit, touch test) disagree
by 26 mm, and the cause is in the arm, not the camera:

- The calibration files were made by moving each joint through its range and mapping that
  range linearly onto the **SO-101** model's joint limits. Nothing ever tied a servo count
  to a known physical angle.
- The model used for sim, RViz and counts→radians is an **SO-101**. The real arms are
  **SO-100**.

Evidence that the zeros are off:

| Observation | Size |
|---|---|
| Follower forearm at commanded zero (should be horizontal) | slopes down about 8°, of which about 2° is sag under load |
| Touch-test fit when joint offsets are allowed | shoulder lift +8°, wrist flex −16° (xy error drops from 7.6 mm to 3.4 mm) |
| Sag under load, follower | 0.02–0.04 rad (1–2°) |
| Sag under load, leader | 0.06–0.12 rad (3.5–7°) |

The fitted offsets are indicative only; they also absorb the SO-101 vs SO-100 shape mismatch.

## What the jig has to deliver

One pose per arm in which **every joint's physical angle is known from geometry**, held
with the servos unpowered. In that pose I read the six servo counts and shift each joint's
calibration range so the counts read the known angles.

So the output of the CAD work that I need back is:

1. The pose the jig holds, as **the angle of each link relative to the previous link (or the
   base plate)**, taken from the CAD assembly. Physical geometry, not model joint values.
2. Which feature on each link defines that angle (e.g. "top face of forearm parallel to
   base plate").
3. For the gripper: whether it is closed, or open to a known gap.

I convert those to model joint angles for whichever model we end up using.

## The arms

| | Follower | Leader |
|---|---|---|
| Kit | SO-100 (Phospho starter pack) | SO-100, **physically identical to the follower** |
| Servos | Feetech STS3250, IDs 1–6, 1 Mbps | Feetech STS3250, IDs 1–6 |
| End of arm | Gripper with Phospho push-fit wrist camera bracket on top of the gripper body | same gripper and camera socket (no handle/trigger) |
| Encoder | 4096 counts per turn, 651.9 counts/rad | same |

Corrected 22 Nov 2026: the "leader" is a second follower-style arm with the same gripper,
camera socket and upgraded servos. **One jig design fits both arms.**

Joint order and servo IDs: 1 shoulder_pan, 2 shoulder_lift, 3 elbow_flex, 4 wrist_flex,
5 wrist_roll, 6 gripper.

The wrist camera bracket pulls out of its socket without tools (see "Answers found" below),
so it is removed for calibration and the jig is designed for the bare SO-100 gripper. Both
arms use the same cradle.

## Model conventions (SO-101 model, currently used by the pipeline)

Files: `ros2_ws/src/so100_description/urdf/so100.urdf` (until 30 Nov 2026 `so101_description/urdf/so101_new_calib.urdf`),
`scenes/so100_with_wrist_cam.xml` (named `so101_with_wrist_cam.xml` until 30 Nov 2026, when its meshes became the SO-100 ones; the chain was always the SO-100's).

Base frame: x forward (away from the base, along the arm at pan 0), y left, z up. The origin
is 38.8 mm behind the pan axis. The desk surface is at z = −2.4 mm. The base plate is
87 × 110 mm in the model.

**Zero pose (all joints 0 rad):** upper arm vertical, forearm horizontal pointing forward,
gripper horizontal pointing forward, jaws opening vertically (moving jaw on top), gripper
slightly open. Renders: `model_zero_pose_side.png`, `model_zero_pose_three_quarter.png`,
`model_zero_pose_top.png` in this folder. These show SO-101 parts; use them for the pose
only, never for surfaces.

Positive directions and limits:

| Joint | Positive direction | Limits (deg) | Limits (rad) |
|---|---|---|---|
| shoulder_pan | arm swings toward −y (to the right, seen from behind) | ±110 | ±1.9199 |
| shoulder_lift | upper arm tilts forward | ±100 | ±1.7453 |
| elbow_flex | forearm tip goes down | ±96.8 | ±1.69 |
| wrist_flex | gripper tip goes down | ±95 | ±1.6581 |
| wrist_roll | (not checked on the bench) | ±160 (upstream had −157.2 … +162.8, see "Jig v3") | ±2.7925 |
| gripper | opens | −10 … +100 | −0.1745 … +1.7453 |

Gripper closed is about −0.15 to −0.17 rad; 0 rad is slightly open.

### Link dimensions (from the URDF joint origins)

| From → to | Along the link | Offset |
|---|---|---|
| Base origin → pan axis | 38.8 mm forward, 62.4 mm up | |
| Pan axis → shoulder lift axis | 30.4 mm forward, 54.2 mm up | 18.3 mm to the side |
| Shoulder lift axis → elbow axis (upper arm) | 112.57 mm | 28 mm |
| Elbow axis → wrist flex axis (forearm) | 134.9 mm | 5.2 mm |
| Wrist flex axis → wrist roll body | 61.1 mm | 18.1 mm |

The SO-100 URDF in the repo (`ros2_ws/src/so_arm_100_description/urdf/`) gives the same
chain to within 1–3 mm up to the wrist (e.g. wrist roll 60.1 vs 61.1 mm). Link **shapes**,
the gripper and the jaw differ.

### Joint axis positions in the base frame (mm)

x forward, y left, z up from the base frame origin. Height above the desk = z + 2.4.

| Point | Zero pose (0,0,0,0,0) | Raised home (0,−0.3,0.3,0,0) | Folded park (0,−1.607,1.549,1.199,0) |
|---|---|---|---|
| Pan axis (shoulder origin) | 38.8, 0, 62.4 | same | same |
| Shoulder lift axis | 69.2, −18.3, 116.6 | same | same |
| Elbow axis | 97.2, −18.3, 229.2 | 62.7, −18.3, 232.4 | −44.3, −18.3, 140.5 |
| Wrist flex axis | 232.1, −18.3, 234.4 | 197.6, −18.3, 237.6 | 90.1, −18.3, 153.5 |
| Wrist roll body | 293.2, −0.2, 234.4 | 258.7, −0.2, 237.6 | 115.6, −0.2, 98.0 |
| Jaw tip (SO-101 jaw, not valid for SO-100) | 397.7, 0.1, 224.2 | 363.2, 0.1, 227.4 | 149.8, 0.1, −1.3 |

Heights above the desk at the zero pose: shoulder lift axis 119.0, elbow axis 231.6, wrist
flex axis 236.8 mm. Model undersides at zero (SO-101 shapes, indicative only): upper arm
107.0, forearm 216.6, wrist 221.1, gripper body 201.0 mm.

The folded park pose is where both arms were left on 19 November with torque off: upper arm
back, forearm folded forward over it, gripper tipped down. The arms stay there unpowered.
It is close to the folded rest pose of the FreeCAD assembly (`SO_5DOF_ARM100_08k v1`).

## Current calibration

Files: `ros2_ws/src/so100_telemetry/config/follower_so100.json`, `leader_so100.json`.
`homing_offset` is 0 for every joint. The driver
(`so100_telemetry/joint_state_publisher.py`) maps counts linearly:

    rad = lower + (counts − range_min) / (range_max − range_min) × (upper − lower)

with `lower`/`upper` the model limits above. All ranges have the same slope, 651.9 counts/rad
(4096 per turn), so re-zeroing is a pure shift of `range_min` and `range_max` by the same
number of counts per joint. `tools/calibration/jig_zero.py` does that shift from the six
counts read in the jig (dry run by default, `--write` to rewrite the JSON).

**Leader: re-zeroed in the v3 jig on 24 Nov 2026.** The first try failed because the wrist camera
bracket was still on (the gripper does not go into the tower with it): it comes out first, as the
procedure says. Seated twice, torque off; every count was steady over five seconds and the two
seatings agreed within 6 counts (0.5°) on every joint. The calibration uses the average. Shift =
jig count − the count the old calibration read as 0 rad; "was" is the angle the old calibration
gave the jig pose.

| Joint | Jig count (seat 1 / 2) | Old zero count | Shift (counts) | Was (°) | Leader range_min–max now |
|---|---|---|---|---|---|
| shoulder_pan | 2016 / 2017 | 2025.5 | −9 | −0.8 | 765–3268 |
| shoulder_lift | 1291 / 1290 | 1270.5 | +20 | +1.8 | 153–2428 |
| elbow_flex | 2209 / 2208 | 2246.5 | −38 | −3.3 | 1107–3310 |
| wrist_flex | 2697 / 2699 | 2635.5 | +62 | +5.5 | 1617–3778 |
| wrist_roll | 2032 / 2038 | 2077.5 | −42 | −3.7 | 215–3856 |
| gripper | 2050 (jaws closed) | | +2 (30 Nov) | −9.8 | 2050–3301 |

So the sweep calibration was good to a degree on the pan, a few degrees elsewhere, and 5.5° out
on the wrist flex, the direction the touch-test fit predicted. The roll was the right way up.
No leader range crosses the encoder seam.

**Follower: re-zeroed in the v3 jig on 24 Nov 2026**, same day, same jig, camera bracket off. It
took four seatings. The pan, roll and gripper repeated to a few counts every time, and the
lift + elbow + wrist-flex total (the gripper's pitch on the tower pad) stayed within 6 counts,
but the elbow and wrist flex traded against each other by up to 20 counts (1.75°) between
seatings: the forearm was not sitting the same way each time. Daniel found a small gap between
the upper arm and the bracket pad before the fourth seating and closed it; that reading, the
only one with every reference confirmed closed, is the calibration. Seatings 2 to 4 agree within
7 counts on the elbow and 9 on the wrist flex, so take ±0.5° as this arm's elbow and wrist-flex
uncertainty from the jig (the leader repeated within 6 counts on everything).

| Joint | Jig count (seat 1 / 2 / 3 / 4) | Old zero count | Shift (counts) | Was (°) | Follower range_min–max now |
|---|---|---|---|---|---|
| shoulder_pan | 2048 / 2048 / 2042 / 2044 | 2047.5 | −4 | −0.4 | 792–3295 |
| shoulder_lift | 2067 / 2074 / 2074 / 2075 | 2047.5 | +28 | +2.5 | 938–3213 |
| elbow_flex | 2081 / 2068 / 2066 / 2061 | 2109.5 | −48 | −4.2 | 960–3163 |
| wrist_flex | 1990 / 1999 / 2003 / 2008 | 1926.5 | +82 | +7.2 | 928–3089 |
| wrist_roll | 2065 / 2063 / 2066 / 2065 | 2104.5 | −40 | −3.5 | 244–3885 |
| gripper | 2085 (jaws closed) | | +28 (30 Nov) | −7.5 | 2085–3336 |

Both arms' sweep calibrations had the same pattern of error (lift about +2°, elbow −3 to −4°,
wrist flex +5 to +7°, roll −3.5°), which is what one expects from the same sweep procedure on
two identical arms. The old table, for reference: follower 796–3299, 910–3185, 1008–3211,
846–3007, 284–3925, 2057–3308; leader 774–3277, 133–2408, 1145–3348, 1555–3716, 257–3898,
2048–3299.

One degree is 11.4 counts, so a jig that fixes a joint to ±0.5° pins the zero to about
±6 counts.

Count wrapping: since 24 Nov 2026 the driver takes the count relative to `range_min` modulo
4096 and splits the unreachable gap in half, so a re-zeroed range may run past 4095 and a count
a little below `range_min` still reads as a small negative angle. Goal counts are written
modulo 4096 too. No calibrated range crosses the seam yet.

## Design guidance

- **Design against the SO-100 CAD, not the SO-101 model.** Every surface the jig touches
  must come from the SO-100 STEP parts (TheRobotStudio SO-ARM100 repository; I have not
  checked which STEP files it ships).
- **Reference printed link faces, not servo horns.** The horn-to-link angle is exactly what
  is unknown: horns go on at arbitrary spline positions.
- **Locate the base plate first**, in a pocket or against two edges, so everything else is
  relative to it.
- **Choose a pose the arm rests in under gravity** with torque off, so nothing has to be
  clamped. The folded rest pose of the CAD assembly is a good candidate. The model zero
  pose is a poor one: the arm is cantilevered and has to be held up.
- **Put contacts far from the joint axes.** Angular error is clearance divided by lever arm:
  0.2 mm at 100 mm is 0.11°; at 20 mm it is 0.57°.
- **Constrain each joint once.** One contact per joint that fixes its angle; over-constraint
  makes the arm bind and sit wrong.
- **Clearance** about 0.2 mm on printed mating faces.
- **Gripper:** closed is its own reference (jaws touching); no jig feature needed unless a
  known open gap is preferred.
- **Wrist roll** needs something flat to register on, such as the gripper's side face against
  a jig wall, and must clear the follower's side-mounted camera.
- **Pan** can be set by the jig's centreline: forearm or gripper centred between two walls
  that are square to the base plate pocket.
- **Backlash and sag:** the servos have play, and the leader sags several degrees under
  load. A resting pose loads each joint in one direction, which is repeatable. Note which
  way each joint is loaded in the jig.

A jig defined by physical geometry survives a later switch of the sim model from SO-101 to
SO-100 (the SO-100 URDF has different joint names and a different zero pose). A jig built
to reproduce "SO-101 zero" would not.

## What happens after the jig exists

1. Put each arm in its jig with torque off and read the counts (`/follower/joint_counts`,
   `/leader/joint_counts`, or the count columns in `tools/jog.py`).
2. Convert the jig's physical pose to model joint angles.
3. Shift `range_min`/`range_max` per joint so the jig counts read those angles.
4. Check with `tools/jog.py`: command zero and measure the forearm against the desk.
5. Redo the camera to base transform (silhouette fit, touch test, depth as a third check).

   Done 30 Nov 2026 with both arms on their jig zeros, fully automated (the follower driven
   through eight silhouette poses and twelve jaw-tip touches by scratch scripts on the desktop,
   `~/claude-scratch/autoviews.py`, `autotouch.py`). Silhouettes + board plane put the camera at
   (0.287, −0.024, 0.742) m in the base frame, optical axis 9.3° from vertical leaning towards the
   base; the twelve touches alone put it at (0.283, −0.011, 0.750), 16 mm and 0.2° away. On the
   19 Nov data, taken with the sweep calibrations, the same two methods had disagreed by 35 to
   60 mm and 3°, so the joint zeros were most of that. Installed as
   `config/overhead_cam_extrinsics.yaml`. *(9 Dec 2026: the 16 mm was not agreement. The silhouette
   solve gave MuJoCo the principal point with the wrong sign and put the camera 17 mm out in y;
   solved again with the sign corrected it lands on the touches' y, (0.286, −0.011, 0.742), installed
   9 Dec 2026 in the extrinsics file and the scene: `docs/experiments.md` E21.
   `tools/calibration/check_scene_camera.py` checks that file, scene and calibration agree.)* Residuals that remain and are not the camera's: the
   model's jaw tip sits 0 to 18 mm above the table at the moment of contact (mean 8 mm, growing
   with reach), and the touch positions scatter 7 mm RMS with no joint offset or tip offset that
   explains them, i.e. the SO-101 model versus the SO-100 arm, plus play under load. Open:
   the RealSense factory intrinsics and a ChArUco calibration differ by 3 % in focal length, and
   the scene's overhead camera (pose and 52° fovy) has not been updated to the measured
   (0.287, −0.024, 0.742), 9.3° tilt and 42.6° fovy yet.

   Same day, the model question: Phospho's SO-100 MJCF (MuJoCo Menagerie `trs_so_arm100`) and
   TheRobotStudio's SO-100 URDF were compared with our `so101_new_calib` chain in MuJoCo. Every
   link offset agrees to 0.1 mm and the gripper envelope is identical (48 wide, −35.2/+30.4 about
   the roll axis, tip 166.5 beyond the wrist axis), so the "SO-101 model" was only ever SO-101
   *meshes* on the SO-100 chain; our zero is the SO-100 model at pitch −90°, elbow +90°, and
   TheRobotStudio's README says the "new calib" zero is the middle of each joint's range (hence
   the 2.79° roll artefact). The meshes were swapped to the SO-100 parts in the scene (renamed
   `scenes/so100_with_wrist_cam.xml`) and the URDF; nothing about the jig, the calibrations or the
   extrinsics changes. The 8 mm tip-above-table at contact is therefore compliance under load and
   the 3 mm touch-detection lag, not geometry.

   Intrinsics, settled 30 Nov 2026: the RealSense factory colour K (fx 616.3, fy 616.3, cx 329.0,
   cy 240.2 at 640 × 480, no distortion) is right. Daniel measured 738 mm from the board's surface
   to the camera glass; PnP of the board with the factory K says 741 mm (the optical centre sits a
   few mm behind the glass). The two ChArUco calibrations of 18 Nov (fx 626 and 636) said 755 and
   769 mm and are wrong: 50 views with the board tilted over 20° in only five, so the focal length
   was loose, and the same views fit nearly as well with the factory K fixed (0.28 vs 0.20 px). The
   board is 28.56 mm per square (171.4 × 257.0 mm over 6 × 9, 2 mm thick on card). **The RealSense
   depth stream reads 4 % short**: a plane fit to the table (186 k points, 2.4 mm RMS) put it at
   709 mm where the tape says about 740. Do not use the depth as a metric check until its
   calibration is looked at (on-chip self-calibration, or the depth-units setting). The scene's
   overhead camera now carries the measured pose and fovy 42.55°.
   Lens distortion, settled the same evening: a third hand-held ChArUco run (43 views, 20 tilted,
   RMS 0.20 px) again gave fx about 2.5 % above the factory value (632) with an unstable k3, but a
   model-free check settles it: the board's rows and columns of corners deviate only 0.1 to 0.2 px
   from straight lines at every image radius out to 340 px, in this run and the 18 Nov one. There
   is no measurable distortion, the factory zero-distortion model stands, and the hand-held runs'
   focal lengths are the usual scale ambiguity of near-planar views at one working distance, which
   the tape measure resolves in the factory's favour. Views kept in
   `~/claude-scratch/overhead_cam_charuco3_views.npz` on the desktop; scratch `straightness.py`.

   Gripper jaw, 30 Nov 2026: the jig leaves it free, so it is set from the closed position. In
   the model the finger pads touch at the joint's lower limit, −0.1745 rad (checked with
   mj_geomDistance between `fixed_pad` and `moving_pad`; the pad gap is 93.8 mm at the 1.745 rad
   upper limit). The jaws rest closed at count 2085 (follower) and 2050 (leader), so each
   gripper range was shifted to start there: follower 2085–3336, leader 2050–3301. The servo
   drives the jaw 1:1, so the span (1251 counts = 110°) is the sweep's and stays.

   Wrist camera (follower), 30 Nov 2026: hand-eye calibration from eleven wrist-camera views of the
   board at different arm poses (automated; scratch `autowrist.py` + `wrist_handeye.py`, OpenCV
   calibrateHandEye/PARK with the calibrated `config/wrist_cam.yaml`, fx 337.5, fy 336.1, cx 340.4,
   cy 236.4, k1 0.071, k2 −0.103). Camera in the gripper frame: (0.8, −46.1, −65.2) mm; 4.4 px mean
   reprojection with one fixed board pose; the hand-placed scene camera had been 12.5 mm and 3.5°
   away. Written into the scene as body `wrist_cam_mount` with fovy 71.06°. The same data gives an
   FK-anchored estimate of the overhead camera, (0.271, −0.026, 0.747) m with the axis 7.5° off
   vertical, 16 mm and 2.9° from the installed silhouette-and-board solution; the board-plane tilt
   from 40 corners is the more trustworthy of the two, so the installed file stands and these
   numbers are its honest uncertainty.

## Answers found 22 November 2026

- **Wrist camera and mount (follower).** The arms are Phospho starter-pack SO-100s. Phospho's
  docs do not name the part, but their photo (`phospho_wrist_camera.jpg`, from
  `phospho-app/docs`, `mintlify/assets/wrist-camera.jpg`) shows a capsule-style webcam held in
  a tall printed U-bracket that stands on top of the gripper body, over the gripper servo.
  Their DK2 unboxing page says: *"You don't need screws or special tools to install them, just
  pop them in the holes on the robot arms"* and *"you can remove the wrist cameras by pulling
  them out of the holes."* It is not one of the TheRobotStudio `Optional/` mounts (none plug in
  without screws), so there is no STEP for it. The camera earlier enumerated on the laptop as
  USB `05a3:9230` "ARC International, USB 2.0 Camera" (generic UVC).
  Daniel's cameras are not the capsule webcam in the photo but the mounting socket on the
  gripper is the same. Both cameras enumerate on the desktop as Sonix Technology
  `USB2.0_CAM1` UVC modules, USB `05a3:9230`, `/dev/video0` and `/dev/video2`.
  **Consequence for the jig: pull the camera out before calibrating** and design the cradle
  for the bare SO-100 gripper. The camera does not move any joint, so removing it costs
  nothing.
- **Printer.** Prusa MK4: bed 250 × 210 mm, 220 mm tall. A single-piece jig for a folded arm
  fits; a jig for an extended arm (~300 mm reach) has to be sectioned and pinned.
- **STEP availability.** The SO-ARM100 submodule (`lerobot-thesis/assets/SO-ARM100/STEP/SO100/`)
  has both full assemblies (`Follower_Specific/SO_5DOF_ARM100_Assembly.step`,
  `Leader_Specific/SO_5DOF_ARM100_Assembly.step`) plus every individual SO-100 part, the
  leader trigger and the leader wrist roll (the latter two are not needed: both arms are
  follower builds). FreeCAD 1.1.1 is installed on the Windows box.

## SO-100 CAD geometry (extracted 22 Nov 2026, FreeCAD 1.1 from the follower assembly STEP)

Source: `assets/SO-ARM100/STEP/SO100/Follower_Specific/SO_5DOF_ARM100_Assembly.step` in the
lerobot-thesis submodule. Extraction scripts are in `tools/cad/` (FreeCADCmd scripts: list
solids, export OBJ + planar faces, servo axes; Blender script for the orthographic renders).
Renders: `cad_rest_pose_side_from_plusX.png` (gripper on the left, base bottom right),
`cad_rest_pose_front_from_plusZ.png`, `cad_rest_pose_top_from_plusY.png`,
`cad_rest_pose_iso.png`. Colours are per part; servos are dark grey.

**Assembly frame.** Not the URDF frame. **Y is up**, Z points forward along the arm, X is
sideways. The base plate lies in the XZ plane: underside ribs at y = 0, plate top at
y = 16.0, plate footprint x ±55.5, z −16.2 … +71.0 (110.9 × 87.2 mm). The assembly is modelled
in the **folded rest pose**: upper arm pointing backward, forearm stacked on top pointing
forward, gripper hanging down in front of the base, jaws opening sideways (±X).

**Joint axes** (from the servo output-shaft cylinders; a point on each axis, mm):

| Joint | Servo solid | Axis direction | Point on axis (x, y, z) |
|---|---|---|---|
| shoulder_pan | STS3215_03a + Passive_Horn | Y (vertical) | (0, –, 45.2) |
| shoulder_lift | STS3215_03a001 | X | (–, 119.0, 75.8) |
| elbow_flex | STS3215_03a002 | X | (–, 126.0, −40.0) |
| wrist_flex | STS3215_03a003 | X | (–, 152.4, 92.4) |
| wrist_roll | STS3215_03a_Wrist_Roll | (0, −0.93, +0.38), i.e. 22.2° forward of straight down | (−0.2, 95.8, 115.4) |
| gripper (jaw) | STS3215_03a004 | (0, 0.38, 0.93), perpendicular to roll | (20.0, 67.1, 106.8) |

Derived: pan axis is 61.4 mm from the back edge of the plate and 25.8 mm from the front edge;
shoulder lift axis is 119.0 mm above the plate underside (matches the URDF's 119.0 above the
desk); upper arm axis-to-axis 116.0 mm; forearm 135.0 mm (URDF 134.9); wrist flex axis to roll
servo horn 61.4 mm along the roll axis (URDF 61.1); the roll axis passes within 0.6 mm of the
wrist flex axis.

**Link angles in the CAD pose** (physical, in the YZ plane, measured from horizontal-forward):

| Link | Direction (Δy, Δz) | Angle |
|---|---|---|
| upper arm, shoulder → elbow | (+7.0, −115.8) | pointing **backward**, 3.5° above horizontal |
| forearm, elbow → wrist | (+26.4, +132.4) | pointing **forward**, 11.3° above horizontal |
| gripper, along roll axis | (−0.93, +0.38) | pointing **down**, 22.2° forward of vertical |

These are the CAD designer's arbitrary rest angles, not round numbers; the jig pose will be
chosen separately. Daniel's bench park pose (0, −1.607, 1.549, 1.199, 0) is the same shape.

**Large planar faces (jig contact candidates, assembly frame).** Normal n, centre c (mm):

| Part | Face | Area | n | c |
|---|---|---|---|---|
| Upper arm (`SO_ARM100_08k_116_Square`) | underside (big flat) | 38 cm² | (0, −0.98, +0.18) | (0, 94.5, 9.6) |
| Upper arm | top side | 23 cm² | (0, +0.98, −0.18) | (−1, 121.6, 23.8) |
| Upper arm | side faces | 6 cm² each | ±X at x = ±35.2 (front end) and ±25 (rear end) | |
| Forearm (`SO_ARM100_08k_Mirror`) | underside | 27 cm² | (0, −0.99, +0.16) | (−6, 124.9, 29.0) |
| Forearm | top | 18 cm² | (0, +0.99, −0.16) | (−9, 146.8, 14.0) |
| Forearm | side face | 12.6 cm² | +X at x = 24.8 | (24.8, 133, 4.4) |
| Wrist pitch/roll housing (`Wrist_Roll_Pitch_08i`) | two parallel flats, 23 mm apart | 11.6 cm² each | ±(0, 0.38, 0.93) | (−13.5, 108.5, 96.9) / (−13.5, 117.8, 119.9) |
| Gripper body (`Wrist_Roll_08c`) | back flat | 18 cm² | (0, +0.93, −0.38) | (−1, 91.2, 117.3) |
| Gripper body | side flats | 7.3 / 6.3 cm² | −X at x = −35.4, +X at x = −15.2 | |
| Fixed/moving jaw | flats | 6 cm² | ±X at x = 11.7 / 26.5 | |
| Base plate | top | 2 × 15 cm² | +Y at y = 16.0 | x 9…52 and −52…−9, z −14…68 |

Note the link flats are **not parallel to the axis-to-axis lines**: the upper arm's underside is
tilted 10.4° and the forearm's 9.2° relative to the base plate in this pose, while the axis
lines are at 3.5° and 11.3°. Any jig face must be derived from the part geometry in the chosen
pose, not from the axis line.

**Mass balance in the folded pose** (solid-PLA volumes × 1.24 g/cm³, servos 60 g; printed parts
are really lighter, so treat as indicative): everything distal of the shoulder, 668 g, has its
centre of mass only 18 mm behind and 9 mm below the shoulder lift axis. The folded arm is
nearly **balanced about the shoulder**, which is why it sits there unpowered, and also why the
folded pose is a poor jig pose for the shoulder: gravity barely loads it and backlash decides
the angle. Distal of the elbow (452 g) the centre of mass is 124 mm forward of the elbow axis,
so the forearm is firmly loaded tip-down; distal of the wrist flex (253 g) it is 26 mm forward,
so the gripper hangs with a clear but small forward preload.

## Jig v3 (22 Nov 2026): the model zero pose, robot stays screwed down, seven prints

This is the one to print. It supersedes v2 on three points raised after v2's renders: the
upper-arm **body** must be vertical (v2 held the shoulder→elbow line vertical, which leans the
body back 14°; the URDF's own "28 mm offset" in the link table above is exactly this); the jig
must reference the base for pan; and the robot stays screwed to the desk, the jig attaches to it.

Files: the rear of the jig as two prints, decided on 23 Nov 2026 so the fork prints flat and
the 200 mm bracket wall prints lying down with its layers along its height:
`so100_zero_jig_rear_base_print_zup.stl` (fork arms, ears, floor and lap tongue with their pins,
plus four Ø6.3 holes for the bracket; prints as exported, floor on the bed, 167 × 196 × 14) and
`so100_zero_jig_rear_bracket_print_zup.stl` (the shoulder bracket: wall, reach-back pad and
gusset on a 60 × 30 × 6 foot plate in front of the wall, with four Ø6 pins 5 long underneath,
two under the wall at z 104.5 and two under the foot's front edge at z 133, x ±20; lying on its
−X side, 204 × 53 × 60, nothing overhangs; glue optional), `so100_zero_jig_bar_print_zup.stl`
(rear stop bar, flat, 167 × 26 × 12), and the front of the jig as four prints, decided on 22 Nov 2026 after the
single front piece (245 long) would not go on the bed: `so100_zero_jig_front_base_print_zup.stl`
(the 6 mm floor z 150…351 with the lap recess for the rear piece and four Ø6.3 through-holes;
printed upside down, top face on the bed, so the underside recess prints without support: 68 ×
201 × 6), `so100_zero_jig_front_post_print_zup.stl` (forearm post with two Ø6 pins underneath, 2.6
long because the base is only 3 mm thick over the rear tongue there; lying on its broad face,
216 × 50 × 14), `so100_zero_jig_front_tower_lower_print_zup.stl` (gripper tower from the floor top
to y 130, two Ø6 pins 5 long underneath at x ±22 and two Ø6 split pins on top at x ±20, all in the
solid channel-walls block; lying on its −X face, 135 × 40 × 68) and
`so100_zero_jig_front_tower_upper_print_zup.stl` (tower cap, channel walls and flank pad from
y 130 up, with Ø6.3 holes 0.5 deeper than the pins; lying on its −X face, 115 × 40 × 68). The towers
drop onto the base and locate on the pins; glue is optional. If you printed before 23 Nov 2026
only the tower upper needs reprinting: removing the gripper roll (below) changed nothing else. Long dimensions are along the
printer's X (250 mm) axis as exported. STEPs in the assembly frame (Y up):
`so100_zero_jig_rear_base.step`, `_rear_bracket.step`, `_bar.step`, `_front_base.step`,
`_front_post.step`, `_front_tower_lower.step`, `_front_tower_upper.step`, and
`so100_zero_jig_with_arm.step` (8 MB, all seven pieces with the SO-100 CAD posed). `jig_zero_pose.json` (pose, axes, reference planes,
feature coordinates), `jig_v3_report.txt` (generator report with contact checks and face probes),
renders `jig_zero_*.png` (`iso`, `iso_rear`, `side_from_plusX`, `front_from_plusZ`,
`top_from_plusY`, `detail_collar_from_rear_above`, `detail_shoulder_from_minusX`,
`detail_post_from_plusX`, `detail_tower_from_front`, `detail_tower_from_plusX`).
Generator: `tools/cad/fc_jig_v3.py` + `tools/cad/so100_pose.py` (`pose_model_zero`), renders
`tools/cad/blender_views3.py`, URDF check `tools/cad/urdf_zero_fk.py`, base study
`tools/cad/fc_base_study.py`. Editable FreeCAD document: `so100_zero_jig_v3.FCStd` (built by
`tools/cad/fc_jig_v3_fcstd.py`, see "Editing in FreeCAD" below; `jig_zero_fcstd_iso.png` is FreeCAD's own
view of it).

### The pose, taken from the URDF this time

`tools/cad/urdf_zero_fk.py` runs the forward kinematics of `so101_new_calib.urdf` at q = 0 and
sums the mesh face areas by normal. At zero the upper-arm mesh's large faces are exactly
vertical and the forearm mesh's large faces exactly horizontal; the axis lines are not: the
shoulder→elbow line is 13.97° forward of vertical (elbow 28.0 mm in front of and 112.6 mm above
the shoulder lift axis) and the elbow→wrist line rises 2.21° (134.9 forward, 5.2 up). The gripper
is **not** rolled: its flats are parallel to the wrist housing and the jaws vertical.

That was not always so. The upstream `so101_new_calib.urdf` had the gripper rolled 2.79° at
zero (`wrist_roll` origin pitch 0.0487 rad; the same quaternion was in the MJCF), and the first
jig faithfully held it that way, which Daniel spotted on the first print (23 Nov 2026: "jig is
holding the gripper at a slight angle"). The number is exactly half the asymmetry of that joint's
limits (−2.7438 … +2.8412 rad = 2.79° ± 160°), so it is where whoever made the URDF happened to
hold the gripper when they set their calibration middle, not a feature of the arm. Removed the same
day: the URDF now has pitch 0 and limits ±2.7925 rad, the scene (then `so101_with_wrist_cam.xml`) the matching
body quaternion (0, 0, 0.7071, 0.7071) and joint/actuator range, `tools/vr/vr_common.py` the same
action bounds, and the generators `ROLL_TILT_DEG = 0`. Only the tower upper print changed.

The SO-100 CAD posed with those body orientations reproduces the URDF chain to 0.1 mm:
elbow − shoulder = (28.00 forward, 112.57 up), wrist − elbow = (134.90, 5.19).

| Link | Zero pose, physically | Defined in the jig by | How to seat it |
|---|---|---|---|
| Base plate | screwed to the desk | fork arms along both side edges (0.25 mm each) and the bar on the rear edge (0.05) | slide the fork in from the front, clip the bar on behind |
| Upper arm | **body vertical**; elbow 28 mm in front of the shoulder axis | the big front flat (z = 87.8) against the bracket pad, x ±22, y 185…205, 76 mm above the shoulder axis (0.75°/mm) | **push the arm forward** onto the pad. The push drives the jig forward onto the bar, which bears on the plate's rear edge, so the push and the jig's reference agree |
| Forearm | **body horizontal**, forward | underside flat on the post, z 159…173 (its solid cross-member), 62 mm from the elbow (0.92°/mm) | press down |
| Gripper (wrist flex + roll) | roll axis horizontal forward; moving jaw on top; not rolled | flank flat on the tower pad, z 312…340, pad plane level at y 201.43, 87 mm from the wrist axis (0.66°/mm) | press down |
| Shoulder pan | arm in the plate's symmetry plane (roll axis at x −0.2, as in the model) | the gripper body's two side flats in a 48.4 mm channel on the tower (walls vertical), 273 mm from the pan axis (0.21°/mm); fork yaw slop ≤ 0.33° | it drops in |
| Gripper joint | model zero is slightly open | not constrained | read closed, or hold it at the model zero |

Posed axes (mm, assembly frame: Y up, Z forward, X left, plate underside y = 0): shoulder lift
(y 119.0, z 75.8); elbow (231.57, 103.80); wrist flex (236.77, 238.71); roll axis along +Z at
(x −0.2, y 236.68). From the CAD's modelled pose: shoulder +100.49°, elbow −91.42°, wrist flex
−76.84°, roll +90.00° about the roll axis.

Gravity does not seat the shoulder here either, and the generator's statics check said so:
with the shoulder free, the elbow sits 14° off the top of its circle and the forearm chain can
slide along the flat supports with almost no change in height, so the restoring torque is
nil. Servo back-drive friction means every joint is hand-seated in any case; the jig only has
to make each push unambiguous and consistent with how the jig itself is referenced.

### Pieces

- **Rear piece**, two prints since 23 Nov 2026 (base 88 cm³, bracket 170). Base: two fork arms
  8 × 14 mm, inner faces at x ±55.71, from z −15.7 to the floor at z 71.25 (the plate is 55.46
  half-wide, 16 thick, chamfer from ≈14.5, and nothing sits outside |x| 22.4 above it, so 14 mm
  arms clear everything); ears at the arms' rear ends (x ±63.7…83.7, 3 mm, Ø6 pins at x ±73.7,
  z −5.7); 6 mm floor x ±63.7 from z 71.25 to 150 with the lap tongue (z 150…180) and Ø6 pins at
  x ±29, z 155; four Ø6.3 holes at x ±20, z 104.5 and 133 for the bracket. Bracket: 60 × 12 wall
  at z 98.5…110.5 (1.8 mm in front of the shoulder clip) from the floor top to y 205, the
  reach-back pad to z 87.85 on a 45° gusset that meets the arm face at y 177.7 (the gusset starts
  at y 167 because the upper arm has a 4 mm boss on its front at x 14…22, y 151…162), a
  60 × 30 × 6 foot plate on the floor in front of the wall (z 110.5…140.5) and four Ø6 pins 5 long.
  The pin pairs are 28.5 mm apart fore-aft to take the moment from the forward push; glue the
  bracket down if it rocks.
- **Bar** (11 cm³): 167 × 5 × 12, front face at z −16.05 (plate rear edge −16.0), cable arch
  26 × 8 in the middle, 3 mm tabs with Ø6.3 holes over the ears. It just drops on.
- **Front piece**, now four prints (base 75 cm³, post 104, tower lower 268, tower upper 159; the
  joints are described in the file list above). As one solid: floor z 150…351 with the lap recess
  and Ø6.3 pin holes; forearm post x −34.4…16, z 159…173, top y 219.52, hollow; gripper tower
  z 300…338 as a 6 mm shell to y 193.4, the flank pad x ±12 about the roll axis, z 312…340, top
  on the flank plane (y 201.43), and the slot block to y 244.8 with a 48.4 mm channel
  (walls z 311…325, 3 mm inside the gripper's side flats, so the gripper can sit
  ±3 mm fore-aft and still be guided).
- The post is x −34.4…16 rather than centred so it prints flush on the bed with the floor; it
  overlaps the forearm's underside for either handedness (see below).

Generator checks: every reference at its nominal gap (fork arms 0.25, bar 0.05, shoulder pad
0.05, post 0.05, flank pad 0.05, slot walls 0.19), nothing else under 0.9 mm (slot walls →
moving jaw 0.92), zero intersection with the arm, zero overlap between the seven pieces, all
seven print STLs closed and manifold, every pin standing on 100 % solid material with its hole
present (post pin tips 0.40 above the rear tongue), bracket pad face at z 87.85 as before.

### Handedness: unresolved, deliberately irrelevant

In the SO-100 CAD the wrist-roll servo sits at x = −12.7 (right of the arm plane); in the SO-101
URDF it sits at +12.5 (left). Either the two generations differ or one model is mirrored. The jig
is symmetric about the arm plane (pad, post overlap, slot and flank pad centred on the roll axis)
so this cannot move a reference, and with the roll offset gone from the model (see above) there
is no sign left to get wrong.

### Procedure

1. Pull the wrist camera bracket out (with it on, the gripper does not go into the tower:
   24 Nov 2026). Torque off. Leave the base screwed down; move cables aside.
2. Seat the bracket on the rear base (four pins, foot forward; glue if you like). Tilt the upper
   arm back a little and slide the rear base in from the front, arms along the plate's sides,
   until the floor is just short of the plate's front edge. Clip the bar onto the ear pins behind
   the plate, cables through the arch. Drop the front base onto the tongue pins, then the post and
   the two tower parts onto theirs.
3. Raise the arm: forearm onto the post, gripper flank onto the pad with the moving jaw on top
   and the body in the channel.
4. Push the upper arm forward until its front face sits on the bracket pad (the whole jig moves
   forward until the bar meets the plate; keep a finger on the pad end), press the forearm and
   gripper down, and read the six counts (`/follower/joint_counts`, `/leader/joint_counts`,
   `tools/jog.py`).
5. Those counts are the model zeros directly (gripper excepted); shift each joint's
   `range_min`/`range_max` so they read 0 rad:

       python3 tools/calibration/jig_zero.py leader --topic          # or --counts a,b,c,d,e,f
       python3 tools/calibration/jig_zero.py leader --topic --write
       cd ros2_ws && colcon build --packages-select so100_telemetry   # config is copied, not linked

   then restart `dual_arm.launch.py`. Both arms were done on 24 Nov 2026 (tables under "Current
   calibration"). Hold the arm onto all three pads while reading and look for gaps: on the
   follower a small gap at the shoulder pad was worth 1° at the elbow.

### Check on the first print

- Fork slides along the plate without force and without noticeable side play; if it is tight,
  the plate may be wider than the CAD: open `CLR_SIDE` in `fc_jig_v3.py`.
- Bar tabs drop onto the ear pins (ream the Ø6.3 holes if needed); the arch clears the cables;
  the bar's front face lands on the plate's rear edge at both ends.
- Shoulder pad meets both front rails of the upper arm at y 185…205 and nothing touches the
  wall below it; with the arm pushed on, a phone inclinometer on the upper arm's side face
  should read vertical, and on the forearm's top flat horizontal.
- Forearm on the post and gripper on the pad at the same time, gripper body sliding in the
  channel without binding (if it binds, open `CLR`).
- Post and towers sit fully down on the base, and the upper tower on the lower, with no rock
  (holes are 0.5 deeper than the pins, so pins must not bottom out; ream the Ø6.3 holes if a pin
  is tight). The post top and the flank pad height are referenced through these joints.
- Nothing on the robot touches the floor or the tower apart from the references.

### Editing in FreeCAD

`so100_zero_jig_v3.FCStd` holds the same geometry as a feature tree rather than as dumb solids,
plus the SO-100 CAD in the zero pose as a reference. Frame as everywhere in this folder: Y up,
Z forward, X left, desk at y = 0. Everything sits in one top-level container, `ZUp`, whose only
job is a 90° rotation about X so the scene stands upright in FreeCAD's Z-up viewport (assembly
Y → FreeCAD Z, assembly Z → FreeCAD −Y, X unchanged); all object coordinates and the spreadsheet
stay in the assembly frame, so keep new geometry inside that container.

- **Params** (spreadsheet): five blocks. *Inputs* are the design choices (`CLR`, `GAP_V`,
  `CLR_SIDE`, `FLOOR_T`, `ARM_T`, `ARM_H`, `EAR_W`, `PIN_X`, pad extents, bracket wall position,
  `GUSSET_DROP`, `FP_X1`, `ROLL_TILT_DEG`, now 0). *Front piece in four prints* holds the pin and
  hole radii, pin lengths and positions and `Y_SPLIT`; *Rear piece in two prints* the bracket foot
  and its pins. *From the posed CAD* are the numbers the generator
  measured off the arm (plate outline, upper-arm front plane `ZF`, elbow z, forearm underside y,
  gripper flank and side-flat extents, roll axis). *Derived* are formulas (fork arm faces, bar
  faces, post, tower, channel, floor end). Every primitive's size and position is an expression on
  these cells, so edit a cell, recompute, and the piece follows. Aliases that look like cell
  references (`AX0`, `FX1`, `Y0`) are not allowed by FreeCAD, hence `AX_0`, `FX_1`, `Y_0`.
- **Jig_rear / Jig_bar / Jig_front** (groups): Part boxes and cylinders, then `Part::Cut`,
  `Part::MultiFuse`, `Part::Common`. The finals are `jig_rear_base`, `jig_rear_bracket`,
  `jig_bar`, `jig_front_base`, `jig_front_post`, `jig_front_tower_lower` and
  `jig_front_tower_upper`, Refine on; everything else in the group is an intermediate and hidden.
  The rear split (23 Nov 2026) is `BracketFoot`, `BracketPin1…4`, `BracketHoles` and the Params
  block "REAR PIECE IN TWO PRINTS" (`BR_FOOT_L`, `BR_PIN_DX`, `BR_PIN_H`). The four-way front (`BelowFloorTop` and
  `UpperHalfspace` cutting boxes, `TowerAssembly` → `TowerAboveFloor` → `TowerLowerPart` /
  `TowerUpperPart`, pins `PostPinA/B`, `TowerPinR/L`, `SplitPinR/L`, holes `TowerHoles`,
  `SplitHoles`) was first built live in the GUI on 22 Nov 2026 and has been in both scripts since
  23 Nov 2026. Two things are set numerically rather than by expression: the rotation *angles* of
  `Channel` and `FlankPlaneCut` (`ROLL_TILT_DEG` about the roll axis, 0 since 23 Nov 2026) and the
  45° of `GussetCut`. Their positions do follow the sheet, so
  changing `ROLL_TILT_DEG` means re-entering those two angles or rerunning the script.
- **SO100_arm**: one `App::Part` per link (`link_base` … `link_jaw`) holding the original SO-100
  solids; each container's Placement is that link's zero-pose transform (`pose_model_zero` now
  returns them as `info["link_matrices"]`). Re-pose a link by editing its Placement; servos are
  dark grey, printed parts orange, plate grey.
- **Reference**: the six joint axes as red lines in the zero pose (the roll axis drawn forward
  through the tower), the desk plane, and three hidden 50 mm squares on the reference flats.
- **Notes**: a text object repeating the frame, the pose numbers and the editing rules.
- Export for printing: select a final, File → Export, STL, then in the slicer rotate so this
  file's Y is the printer's Z (rear base and bar), or lay the piece on its −X face (rear bracket,
  tower parts), its broad face (post) or upside down (front base). The script
  checks the finals against the generator's STEPs: symmetric difference under 5 mm³ for every
  piece, which is the 3-decimal rounding of the pose constants.

Regenerating it is two steps, because FreeCADCmd cannot write the GUI half of an FCStd
(colours, visibility, camera): `tools/cad/fc_jig_v3_fcstd.py` under `freecadcmd.exe` (env
`FC_OUTDIR`, optional `FC_REFDIR` pointing at the generator STEPs for the comparison; about five
minutes, most of it loading the assembly STEP) builds the geometry and records the view properties,
then `tools/cad/fc_jig_v3_gui_finish.py` under `freecad.exe` (env `FC_FCSTD`) opens it, applies
them through real view providers, takes three screenshots, saves and quits. Both scripts are in
`tools/cad/`; the Notes object inside the document repeats this.

The script version of the geometry (`fc_jig_v3.py`) remains the source for the STEPs, STLs,
contact checks and renders; the FCStd is for exploring and editing. If an edit in FreeCAD is
kept, carry it back into `fc_jig_v3.py` (or into `fc_jig_v3_fcstd.py`, which builds the document)
so the two do not drift.

## Jig v2 (22 Nov 2026): two pieces, level base, base plate in a pocket — superseded by v3

Same idea as v3 but with the robot lifted into a pocket on the jig, no base reference beyond
that pocket, and the shoulder→elbow **line** held vertical instead of the upper-arm body, which
leans the body back 14° and is not the model zero. Generator kept as `tools/cad/fc_jig_zero.py`
(`so100_pose.pose_zero`); its outputs were removed from this folder.

## Jig v1 (22 Nov 2026): folded pose, gripper tilted 30° forward — superseded by v2

Kept because it is small, one piece, and every joint in it is gravity loaded; it gives known
angles rather than zeros. `so100_jig_with_arm.step` for it was removed from the repo (8 MB);
regenerate with `tools/cad/fc_jig.py` if needed.

Files in this folder: `so100_homing_jig.step` (jig, assembly frame, Y up),
`so100_homing_jig_print_zup.stl` (same jig rotated Z-up and sitting on z = 0),
`jig_pose.json` (axes, reference planes, clearances), renders `jig_*.png`
(`jig_iso`, `jig_iso_rear`, `jig_side_from_plusX`, `jig_front_from_plusZ`, `jig_top_from_plusY`
and three `jig_detail_*` close-ups of the wedge and cradle). Generator: `tools/cad/fc_jig.py` with
`tools/cad/so100_pose.py` (FreeCADCmd), renders by `tools/cad/blender_views2.py`.

### The pose, as physical geometry

Frame as in the CAD section: Y up, Z forward, base plate underside at y = 0. All angles are in
the arm's vertical plane (YZ) and measured from horizontal-forward (+Z), positive = up.

| Link | Defined by | Direction of the axis-to-axis line |
|---|---|---|
| Base plate | sits in the pocket on its underside ribs | horizontal |
| Shoulder pan | upper arm's rear side flats (x = +24.8 / −25.2) in the 50.4 mm cradle slot | arm in the plate's symmetry plane (pan axis x = 0, arm centreline x = −0.2) |
| Upper arm (shoulder lift → elbow) | underside flat resting on the cradle pads | **pointing backward, horizontal** (elbow axis at the same height as the shoulder lift axis, 119.0 mm above the plate underside) |
| Forearm (elbow → wrist flex) | **physical fold stop**: the forearm's side rails rest on the upper arm (contact at x ≈ ±18…23, z 30…79, exactly as the CAD assembly is modelled) | **+14.75° above horizontal, pointing forward**; interior elbow angle 165.25° |
| Gripper (roll axis) | back flat of the gripper body (33 × 17 mm) leaning on the 30° wedge | **pointing down, 30° forward of vertical** (−60° from horizontal-forward); 74.75° tip-down relative to the forearm line |
| Wrist roll | the −X flank of gripper body, roll servo and wrist housing (one plane, x = −35.4) against the roll wall | jaw hinge axis lies in the arm's vertical plane (jaws open sideways); flank plane is vertical and parallel to the plate's symmetry plane, 35.2 mm from the roll axis |
| Gripper | closed (jaws touching) | — |

Posed joint axes (mm): shoulder lift (y 119.0, z 75.8); elbow (119.0, −40.2); wrist flex
(153.38, 90.35); roll axis through (x −0.2, y 100.42, z 120.82) with direction
(0, −0.866, +0.500); jaw hinge axis direction (0, 0.5, 0.866) at x = 20.0. Relative to the
CAD assembly's modelled pose this is shoulder −3.48°, elbow 0°, wrist flex −4.30°.

Why this pose: the folded arm is near balance about the shoulder, so the shoulder preload is
weak in any folded variant (see the mass-balance note above). Tilting the gripper 30° forward
keeps the jaw tips above the plate level (no pedestal, tips end 4 mm above y = 0 and 10 mm above
the bench), gives the wrist a clear forward preload (~0.8 N on the wedge), and leaves the
shoulder with ~0.5 N rear-down on the pads (centre of mass ~13 mm behind the axis with servos
62 g and printed parts at 55 % density). The elbow is loaded hard onto its fold stop. Pan and
roll have no gravity preload: nudge the upper arm against a slot wall and twist the gripper
onto the roll wall; servo friction holds them.

### Jig features (all contacts 0.2 mm clear of the CAD, pocket 0.3 mm)

- **Floor** 6 mm, footprint 122 × 218 mm (x −61…61, z −64…154), total height 108 mm. Print
  flat, no supports: the wedge face is 60° from horizontal, the pad tops 14°.
- **Base pocket**: 5 mm ring, 8 mm tall, following the plate outline (sliced from the CAD at
  mid-thickness, 0.3 mm offset). No key in the rear clamp slot; the front recess around the
  small clamp tab is left open.
- **Rear cradle** behind the plate (z −60…−17): two 10 mm walls, inner faces x = −25.4 and
  +25.0 (slot 50.4) up to y = 102; sloped pad between them under the upper arm's underside
  flat (top rises 13.97° toward +Z, y = 73.2 at z = −58 to 79.6 at z = −32); central well
  x ±18 open for z > −42 so the servo-driver board / cables on the back of the base have room;
  4 mm back wall.
- **Wedge** x −12…8, back face z = 104.5, top y = 75.5, front face = the contact plane through
  (−3.7, 73.2, 108.6) with normal (0, 0.499, 0.867). 3 mm thick at the top, 50 mm at the floor.
  It stands 1.5 mm clear of the shoulder clip and 2 mm from the open moving jaw; closing the
  jaw moves it away.
- **Roll wall** 8 mm thick, face x = −35.6, z 115.5…149, up to y = 98, with a floor buttress.

Clearance report from the generator: every designed contact at 0.20 mm (cradle pad → upper arm
0.19), nothing else closer than 1.0 mm (cradle → plate 1.0, wedge → moving jaw 2.0, roll wall →
roll servo 1.5), zero volumetric intersection, STL closed and manifold, 375 cm³ solid volume.

### Procedure

1. Pull the wrist camera out of its socket. Power off / torque off.
2. Drop the base plate into the pocket (controller cables out the back through the cradle well).
3. Fold the arm: upper arm back and down until its rear end sits in the slot and on both pads;
   forearm folded down onto the upper arm; gripper hanging and leaning back onto the wedge;
   close the jaws by hand. Nudge the upper arm against one slot wall and twist the gripper so
   its flank touches the roll wall. Everything should sit without being held.
4. Read the six counts (`/follower/joint_counts`, `/leader/joint_counts`, or `tools/jog.py`).
5. Convert the pose above to model joint angles and shift each joint's `range_min`/`range_max`.

### Check on the first print

- Both rear pads and the wedge in contact at the same time, and the forearm resting on the upper
  arm with no daylight. If the forearm floats, the elbow is undefined and the fold stop needs
  a look (the CAD assembly rests it on the rails at x ≈ ±18–23).
- The servo-driver board and its cables at the back of the base clear the cradle pads and the
  back wall (the CAD has only the mounting plate, not the board).
- No cable runs along the upper arm's underside where the pads touch (z −58…−32, |x| 18…25).
- Roll wall and slot walls: the arm should drop in freely; if it binds, the pocket or slot can
  be opened by editing `CLR`/`CLR_POCKET` in `fc_jig.py` and regenerating.

## Open questions

- Which model the sim uses long term (SO-101 as now, or an SO-100 model). Does not block the
  jig if the pose is defined by geometry.
- ~~Whether the SO-ARM100 repository has STEP files for every SO-100 part in this build,
  including the wrist camera mount and the leader handle.~~ Answered above: everything except
  the Phospho camera bracket, which is removed for calibration anyway. Both arms are
  follower builds, so only `Follower_Specific/` matters.
- Wrist roll positive direction has not been checked on the real arm.
- Which side the wrist-roll servo is on (SO-100 CAD: right; SO-101 URDF: left). The v3 jig is
  symmetric so it does not care, and since the roll offset left the model nothing else does either.
- The calibration board card thickness (3 mm assumed) is unmeasured; irrelevant to the jig
  but relevant to the touch test afterwards.
