# Scripted expert (`so100_expert`): autonomous pick-and-place demonstrations

The expert picks the white 2x4 Duplo off the table and puts it in the bowl using the overhead
camera, the wrist camera and the MuJoCo model, on the same topic contract as everything else, so
it drives the real follower or the sim backend unchanged. With `record:=true` it drives the
recorder's services, so every successful episode becomes a dataset episode without a human on
the leader arm. It also publishes the block's base-frame position on `/target_point`, which is
the coordinate vACT+ conditions on, so `meta/episode_scenes.json` is filled exactly.

Idea borrowed from the Reality Check hackathon (Daniel's DAVE team, 28-29 Nov 2026): a scripted
expert with privileged calibration generates the demonstrations; the learned policy sees pixels.

```bash
tools/expert.sh real                               # one episode, nothing recorded
tools/expert.sh real -p episodes:=20 -p robot_reset:=true    # the robot puts the block back itself between episodes
tools/expert.sh real -p episodes:=0 -p robot_reset:=true     # just take the block out of the bowl and put it on the table
tools/expert.sh real -p dry_run:=true              # detect and plan only
tools/expert.sh real -p episodes:=20 -p record:=true -p variation:=0.5   # with tools/record.sh real ... running
tools/expert.sh sim  -p episodes:=20 -p record:=true -p variation:=0.5   # with so100_sim sim.launch.py and tools/record.sh sim ... running
```

Watch it: `rviz2 -d $(ros2 pkg prefix so100_description)/share/so100_description/rviz/expert.rviz`
shows six images. `/expert/overhead` and `/expert/wrist` are the annotated views (detections; where
the model expects the block, orange cross, and the blob it chose, green circle).
`/expert/overhead_mask` shows what the block detector sees: the block-colour mask (magenta), the
bowl-colour mask (blue), the workspace (cyan), the bowl exclusion circle, and every block-colour
component with its verdict (green chosen, orange passed, red rejected with the reason: outside,
bowl, area, aspect) and its size in millimetres. `/expert/wrist_mask` shows the wrist detector's
adaptive threshold mask (magenta kept, dark red removed by the silhouette prior), the search
window, the predicted silhouette (orange) and the chosen blob. There is no learned model in the
expert: this is HSV thresholds, connected components and the MuJoCo model. `save_images:=<dir>`
also writes the views per stage (`epNNN_before`, `_look1..4`, `_lookN_mask`, `_grasp_wrist`,
`_lift_*`, `_release_wrist`, `_after`, `resetNNN_*`).

## One episode

1. **See** (`perception.py`). White blob of the right size and aspect in the overhead image,
   filtered in base-frame units (workspace x 0.10..0.42, |y| <= 0.33) so the batten behind the
   base and anything off the table drop out; pixel to world by ray/plane intersection at the
   block's top height; yaw from the blob's long axis. Bowl: largest blue blob (real) or the
   `bowl_xy` parameter (sim, whose container is light grey). Waits until a block is seen outside
   the bowl, so a person can just keep putting it back.
2. **Plan** (`kinematics.py`). Jaw axis across the block's width (wrist roll solved numerically,
   heading is linear in roll), fixed jaw tip placed `grasp_margin` (8 mm) outside the block's
   face, pitch 10 deg from vertical. Every joint-space move is checked in the model first: no
   mesh below `floor`, no self-collision.
3. **Look** with the wrist camera from `servo_heights` (12 cm, then 6 cm), each from a pose that
   puts the block near the image centre. Two heights because on the real arm the kinematic chain
   error changes as the arm reaches down: aligned to 2 mm at 12 cm, the jaws still landed on the
   block's edge at the grasp (2 Dec, two attempts), so the last look is as low as the whole block
   still fits in the frame. The look is done *before* recording starts and the arm returns home,
   so recorded episodes contain only home -> grasp -> place -> home. The block position is re-estimated by matching the *predicted silhouette
   centroid* of the block (box plus studs, projected through the hand-eye calibrated camera) to the
   measured blob centroid, two Newton steps. Model errors cancel in the difference with the
   overhead estimate because both use the same model at the same measured joints. Repeated once
   after moving. A blob far smaller than a block at that distance is rejected; the blob nearest
   the expected pixel is taken, not the largest (a laptop screen at the table edge is bigger).
4. **Descend** straight down with IK per 4 mm step until the fixed jaw tip touches the table
   (`grasp_to_table`), then back off 4 mm and close. Two contact guards (see below): the servo
   load on the shoulder and elbow stepping away from the direction they hold gravity with (the
   primary; fires within 2-3 steps of the touch), and the measured tip height falling behind the
   command, confirmed by holding the command still (the backup).
5. **Grasp**: close, wait until the jaws stop (the real driver limits them to 0.5 rad/s, so a
   full close takes about 2 s). Accept `closed_on_air` < angle < `grip_max`.
6. **Lift** to `carry_z` (15 cm), **carry** to above the bowl, **place**: descend over the bowl
   until the block touches (`place_z` or contact), open, step `release_step` (12 mm) toward the
   moving jaw so the block no longer leans on the fixed pad, withdraw upward, home.
7. **Verify**: real, the bowl region gained a block's worth of bright pixels and the block is no
   longer where it was; sim, the block's true pose from `/sim/target_truth` is within
   `bowl_radius` of the bowl. Then `recorder save` or `discard`, and in sim `/sim/reset`. A start
   queued behind the previous episode's encoding is waited for (`/recorder/status`) before the arm
   moves, otherwise the first seconds of the episode would be missing.

`variation` (0..1) scales random changes to pitch (+-8 deg), hover height (+-2 cm), speed and
pauses, so demonstrations are not identical.

## What the sim taught (2 Dec 2026, iterating unattended against the truth)

- **Gripper interpolation bug.** Moves interpolated from the measured joints; holding the block
  the gripper reads ~0.39 rad with the command fully closed, so the first command of every carry
  released the squeeze and the block dropped within half a second. The gripper is never
  interpolated now. This also affected the real arm.
- **The jaws do not drop a tilted block.** Opened over the bowl, the block stayed hooked on the
  fixed jaw and rode home in 6 of 8 episodes. Placing (lower until touch, then open) fixed it:
  6/6 after.
- **Wrist centroid bias.** Back-projecting the blob centroid onto the top plane was biased toward
  the camera by up to 18 mm (the blob includes a side face). The silhouette fit brings the estimate
  within 2-3 mm of the truth.
- **Jaw width readings.** A square grasp of the 32 mm block reads ~0.39 rad in the model because
  the pads touch well inboard of the jaw tips; the real arm read 0.12 for what looked like a
  held block: the real gripper mapping differs from the model and is worth checking.
- A 3 mm jaw margin put the fixed jaw on the block's edge; 8 mm clears it.
- The sim's `camera_info` topics collide with the real cameras' when both run; the sim expert takes
  intrinsics from the scene model (`camera_model:=scene`).

## The robot resets the block (`robot_reset`)

After a verified success the expert picks the block back out of the bowl and puts it down at a
random spot in `reset_area` (x 0.17-0.30, y -0.05-0.20) with a random heading, so episodes run
unattended and the block positions and yaws in the dataset vary. The reset is not recorded. In
the bowl the block is found as the largest bright blob inside the bowl circle (colour is no use
there: the white block takes the bowl's cast), and at least half a block's area, because the bowl's
own highlight is about 0.4 of one. The grasp side is chosen so the open moving jaw is toward the
bowl centre, clear of the wall. One wrist look from 12 cm refines it (a blob larger than 2.5
blocks is the bowl interior and is ignored). The descent stops on contact (`bowl_floor_z` is only
the height the overhead estimate assumes), the jaws close, the arm lifts to `carry_z`, carries to
the random spot, descends until the block touches the table, opens, steps off, goes home. After a
failed episode the block is not in the bowl, so no reset is attempted (the sim falls back to its
reset service). A failed reset is retried once; if the block is still in the bowl after that the
loop waits for a person (`episodes:=0 robot_reset:=true` also empties the bowl on demand). In the sim the reset takes the block's true pose, since its light-grey container
defeats the brightness detector.

Real, 3 Dec: reset-only run picked the block out and put it down; the full cycle (episode, reset,
episode) succeeded once and then stalled: the follower driver lost its USB serial link for a second
during the move home, the streamed path was lost, the arm stayed over the block and the next
episode waited for a block it could not see. Hence: `move()` checks the arm arrived (resends the
path once), raises on joint states older than a second, and the scene wait goes home first. The
next cycle ran pick, drop, reset, pick, drop, reset unattended (2 of 3 episodes, 2 of 2 resets);
the second reset's put-down pressed the block into the table at full chain deflection and dragged
it sideways, leaving it on its side, which the following cycle could not grasp (the silhouette
model assumes an upright block; a side-lying one gives an overhead blob of ~600 px and a 6 cm look
that disagrees with the 12 cm look by 2 cm). The put-down now eases off before opening and lifts
1 cm before the side step, the 6 cm look only applies corrections under 10 mm, and a small blob is
warned about. Another real failure mode seen: the overhead camera's auto white balance drifted
yellow and halved the block's mask; the saturation bound is 95 now, but locking the RealSense
white balance and exposure would be better for the dataset as well.

## A block on its side, and retries steered by touch

The overhead rectangle's short side in metres says how the block lies: 31-34 mm is upright, 19-25 mm
is lying on a long side (19 mm across the jaws, 32 mm tall, no studs on top). The detection
carries width, height and a studs flag, and the plan, the wrist-look silhouette and the grasp use
them, so a fallen block is picked across its 19 mm thickness and dropped in the bowl like any
other. The sim lays the block on its side with `sim.launch.py block_side:=true`.

The looks' estimate is sometimes 1-3 cm off in a pose-dependent way (3 Dec: the 12 cm look right
and the 6 cm look wrong at one place, the reverse at another), so the grasp no longer arbitrates
between them: the touch does. A contact at block height means the jaw is on the block: back up,
move the tip 15 mm outward (away from the moving jaw) and descend again. Closing on air after a
table contact means the block is not between the jaws: move 12 mm inward and try again. Three
goes, all inside the recorded episode (bad picks are acceptable in the demonstrations).

## What the wrist look may and may not do (3 Dec, afternoon)

With the tape patch gone the overhead estimate alone grasped 2 of 2, while the wrist looks were
producing 4-7 cm "corrections": at 6 cm the lamp's reflection on the glossy table merged with the
block into a 24000 px blob, and at 12 cm a half-shadowed block gave a partial blob that the
silhouette fit extrapolated. So the wrist detector now only looks inside the predicted silhouette
grown by 3 cm at the block's depth (the reflection is outside it), and a correction over `look_max`
(15 mm) on the table is ignored: every larger one today was wrong, and the touch-steered grasp
retries cover residual errors. Looks in the bowl keep the 4 cm limit (`servo_max`), the floor
height there is a guess. In the sim both looks now agree with the truth to 2 mm.

**Result, 3 Dec 13:50: ten episodes of ten and nine resets of nine, unattended** (one reset
needed its retry). Grasps read 0.12-0.15 rad; two grasps used a touch-steered retry; the wrist
looks were ignored in most episodes under `look_max` and the overhead estimate was enough. The bowl
crept from x 0.26 to 0.37 during the run, pushed by the drops and the resets; it is re-detected
every episode, but at some point it leaves the arm's reach, so it wants weighing down or fixing.

## First recorded real dataset (3 Dec 2026, 15:00)

`~/claude-scratch/real_collect.sh danbhf/so100_real_expert_v0 10` on the desktop: recorder
(`tools/record.sh real ... keys:=false`) plus the expert with `record:=true robot_reset:=true
variation:=0.5`. Ten of ten episodes recorded, 9080 frames at 30 fps, 27-33 s each, about 30
dropped and 100-200 late (>50 ms) frames per episode, `episode_scenes.json` filled with the block
position per episode, both cameras at 640x480, state and action in radians. Daniel fixed the bowl
down during the run; the expert re-detected it at once. A 20k-step ACT run on it started straight
away (`tools/training/train_act.py`, ~50 min on the RTX 3080 Ti) as a smoke test. `_v1`: 19 of
20 episodes recorded (16931 frames; one verify said the block was not in the bowl). Ten in-bowl
reset grasps closed on air at the bowl's new spot before their retry got the block, so the in-bowl
grasp now has the same touch-steered search as the table grasp (12 mm inward, then 12 mm outward of
the first spot). `_v2`: 19 of 20 (17278 frames); its one miss was a false verdict (the block
landed on the bowl's own highlight, so the brightness gain was small): the verify now also
accepts the in-bowl block detector. The in-bowl wrist look is off by default (`bowl_look`): the
bowl's shiny interior kept passing as the block, while the overhead estimate plus the touch retries
got every reset in the end. `_v3` (20) followed. The 20k-step ACT smoke run on `_v0` finished
(loss 0.0625, `outputs/train/so100_real_expert_v0_20261203_151105/final`), and
`tools/training/check_checkpoint.py` loads it and predicts plausible radians (0.2 rad error on a
home-pose frame), so dataset, trainer, checkpoint and loader agree end to end. `_v3`: 14 of 20
(12924 frames): a reset released the block from 26 mm up after a spurious put-down contact (now
re-descends), it landed on its side, and the side-lying grasp failed 5 of 5 on the real arm: a
block on its side is 32 mm tall and the real moving jaw's closing arc passes over anything that
tall when the tips are at the table, so the jaws shut underneath it (the sim's jaw boxes catch it
anyway). A side-lying block is now gripped with the tips 17 mm up.

Training on everything: LeRobot's `aggregate_datasets` produced a merged set whose video files did
not match its own metadata (frame index beyond the file), so `tools/training/train_act.py` takes
several comma-separated datasets instead (`MultiLeRobotDataset`, stats aggregated). The 80k-step
run on v0+v1+v2+v3 (62 episodes, 56213 frames) started 3 Dec 17:13, ~3.3 h on the 3080 Ti, output
`outputs/train/so100_real_expert_v0_plus3_20261203_171318`. Next: the policy node.

## Contact from servo load (3 Dec 2026)

The Feetech load register (published by the driver as `effort`, fraction of full torque; the sim
publishes actuator force the same way) is the contact sensor. Real traces from the touch test
(`touch_test:=[x, y]`, which descends onto the bare table and prints z_cmd, z_meas and the loads
per sample) showed, at four poses from x 0.16 to 0.28:

- The table is at the model's z 0.000-0.003 everywhere tried, so the chain is good in z; the
  earlier impression of 1-2 cm of error came from the lag guard firing late while the arm pushed.
- The chain is soft: 10 % of full torque deflects the tip 1-2 cm, so after a touch the measured
  height keeps following the command down and the lag guard is late.
- A touch ramps the shoulder_lift and elbow_flex loads by 0.015-0.05 per sample away from the
  sign they hold gravity with, and the ramp keeps growing while the command advances.
- Free descent: a stick-slip of 10-15 mm when the arm starts moving (the servos' lost motion), and
  the shoulder's gravity load falling as the arm reaches down (up to 0.07 over 7 samples at
  x 0.28). The elbow stays within 0.01 of flat in both, so a touch is: summed push > `load_guard`
  (0.05) with the elbow's share > `load_guard_elbow` (0.02), on two consecutive samples.
  Confirming by holding the command still does not work: with the goal stationary the elbow
  load relaxes within a sample.
- With that rule the guard fired in 4 of 4 touch tests with zero push seen in free descent, at
  measured tip heights between -11 and +8 mm.
- The sim's actuators are soft position servos, so its push on a touch is small and its elbow
  does not push; `tools/expert.sh sim` sets `load_guard 0.04`, `load_guard_elbow 0`, and the lag
  guard (which is sharp in the stiff sim) does most of the work there.

The driver logs each servo's P/D/I gains, dead zones, acceleration (41), maximum acceleration
(85), torque limit, voltage and temperature once when it opens the port, read-only (idea from
Vato Labs' STS3215 system identification, vatolabs.com/sysid-report, which also found a 24-27 mm
direction-dependent stopping point at P 16 against the factory 32). Read on 3 Dec: follower
P=16 D=32 I=0 on all six (LeRobot's values), acceleration 0, max acceleration 254, max torque 1000
(gripper 500), torque limit 400 (ours); leader P=6-15. So the follower runs the soft LeRobot
gains, which is consistent with the 1-2 cm per 10 % torque compliance measured above. Raising P
toward 32 is a servo setting change for Daniel to decide.

Sim diagnostics: `sim.launch.py block_yaw:=55` fixes the block's yaw on reset; the expert's
`descent_images:=true` saves overhead and wrist frames at every descent step; the sim publishes
the block's true yaw on `/sim/target_truth_yaw` and the expert logs it with the truth. These found
the one failure left in the sim: every block grasped at yaw 45-70 deg (the extreme wrist roll,
where the 10 deg pitch leans across the jaws) rode home after opening, because it still leaned on
the fixed pad; the release step fixed it (yaw 55 and 62 on demand, then 8/8).

## Real arm, state on 3 Dec 2026

Seven live attempts, five before switching to the sim and two after with the sim-found fixes. Open-loop, the pick position was 13-30 mm off
(the kinematic chain error at that pose), which the wrist look corrects. The third attempt picked,
carried and placed the block in the bowl; the later ones hit the faults listed above before they
were understood. Table and chain droop: the model tip reads 0-18 mm above the table at contact
depending on reach (`sag_per_m`, `sag_from_x`), and the contact guard covers the rest. The two
attempts after the sim work (block at x 0.24) both aligned to 2-5 mm at the 12 cm look and then
closed on air: the jaws landed on the block's edge and tipped it over, i.e. another 2-3 cm of
chain error appears between the look height and the grasp. Hence the second look at 6 cm, whose
detection failed the first time on the camera's green cast (fixed offline against the saved
image: 8870 px blob where 3051 were found). Live on 3 Dec, block at (0.19, 0.13): the 12 cm look
corrected 28 mm, the 6 cm look another 22 mm, grasp at 0.142 rad, carried and placed in the bowl,
verified. First clean run with the two-height look. The place contact fired 22 mm late (model lag
guard) at tip z 0.062, harmless with `place_z` 0.03 over the real bowl. The real gripper reads
-0.015 closed on air and about 0.12-0.14 on the block, against -0.17 and 0.39 in the model.

Live after the load guard and the release step (3 Dec, block at (0.18-0.20, 0.12-0.21)): two
episodes succeeded (gripper 0.142 rad on the block, drop into the bowl, verified), one closed on
air after the 6 cm look wandered 2 cm on a block cut by the frame edge (since then a cut blob
gives no correction). Episodes are dropped into the bowl, not placed: Daniel's call, the bowl is
deep enough.

## Parameters (defaults in `expert_node.py`)

Topics and services: `image_topic`, `wrist_topic`, `state_topic`, `command_topic`,
`enable_service`, `target_topic`, `reset_service`, `truth_topic`; model: `scene`, `extrinsics`,
`camera_info`, `wrist_info`, `camera_model` (info|scene); motion: `home`, `speed`, `carry_speed`,
`hover_z`, `servo_heights`, `carry_z`, `grasp_tip_z`, `grasp_to_table`, `grasp_margin`,
`pitch_deg`, `open_angle`, `floor`, `descent_step`, `contact_guard`, `load_guard`,
`load_guard_elbow`, `sag_per_m`, `sag_from_x`, `keep_roll`; bowl: `bowl_xy`, `bowl_radius`,
`bowl_drop_z`, `bowl_pitch_deg`, `place_z`, `release_step`; checks: `closed_on_air`, `grip_max`,
`servo_max`; reset: `robot_reset`, `reset_area`, `bowl_floor_z`; run: `episodes`, `record`,
`finish_recorder`, `variation`, `seed`, `save_images`, `dry_run`; diagnostics: `touch_test`,
`touch_roll`, `descent_images`.
