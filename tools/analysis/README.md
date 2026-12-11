One-off analysis scripts behind `docs/experiments.md` E16 to E25 (why a policy trained on the real arm
fails in the sim, and what was measured on the arm about it). Run from the repo root with the Windows training venv (mujoco, lerobot, torch, scipy); they
have the dataset root `F:/lerobot_data/danbhf/so100_real_teleop_v0_clean` and the T7 checkpoint written
in. The maintained tools are `tools/sim_replay.py`, `sim_gap.py`, `sim_look.py`, `sim_look_fit.py`,
`sim_plate.py`, `sim_policy_eval.py` and `sim_replay_dataset.py`.

- `replay_grasp_geometry.py`: where the sim gripper is, with the arm at the real measured joint angles,
  when the real gripper closed on the block (needs `outputs/replay/so100_real_teleop_v0_clean_physics/replay.csv`
  from `sim_replay.py`).
- `gripper_geometry.py`: sim jaw opening against gripper angle; jaw height at the real grasps.
- `replay_trace.py <episodes>`: command, real state and sim state around the grasp.
- `overhead_region_ablation.py "<look>"`: real/sim composites of the overhead image by region.
- `pair_full.py "<look>" <episode> <frames> <out.png>`: full-resolution real/sim pairs.
- `touch_droop.py "<logs>"`: model-against-real jaw height at table contact from the expert's touch
  tests (`tools/expert.sh real -p "touch_test:=[x, y]" -p descent_step:=0.002`, one log per point).
- `touch_droop_fit.py "<logs>" [--plot out.png]`: which shape fits those height differences (line or
  curve in reach, sideways term, joint compliance under gravity, fixed angle or height errors), and a
  3D figure of them.
- `touch_points.py "<logs>" [--csv out.csv] [--trace tag]`: the same touch tests from logs that carry the
  joints at every step (expert from 9 Dec): three estimators of the touch side by side. E18 shows why
  none of them is reliable at far reach; kept for the comparison.
- `bench/sweep_touch.py <out dir> <list file>`: the touch test that replaced it (E18). Lowers the tip by
  one joint moving one way at a constant rate until the motors' load has reversed, records the way back
  up, one CSV per touch. List lines: `tag x y pitch_deg [sl|el] [roll]`.
- `sweep_points.py "<csvs>" [--csv out.csv] [--trace tag]`: per sweep, the model height at the touch (two
  independent corners), at lift-off, and at zero motor load (way down, way up, midway).
- `sweep_fit.py <points.csv>`: repeatability, elbow against shoulder sweeps, +y against -y, pitch, and
  fixed-error against compliance models for the touch height and its two parts.
- `sweep_plot.py <points.csv> <out dir>`: the two figures of E18.
- `sweep_side.py <points.csv> <out.png> [--cond arc]`: side to side: the touch height across the mat, +y
  spots against their mirror images (a tilt), and both sides against straight ahead at the same distance
  from the pan axis.
- `sweep_weight.py <points.csv> --base w0a,w0b --load w73:0.073 ...`: the added-weight test (E19): change
  of the touch height with a known mass on the wrist piece against what joint compliance predicts, the
  compliance that fits, and what a unit of motor load is worth in torque.
  `bench/weight_stage.sh <cond>` ran one stage of it.
- `bench/hover_frames.py <out dir>`, `frame_shift.py <ref.png> <others> --roi name:x0,y0,x1,y1`: overhead
  frames of the arm held clear of the mat at five reaches, and how far a region of the image moves
  between frames (to 0.05 px; `--selftest` moves the reference by known amounts).
- `bench/bowl_place.py <reference.png> <live.png> [overlay.png]`: where the bowl's rim is in a live
  overhead frame against a reference frame, in mm and as a direction to move it.
- `bench/bowl_guide.py`: the same measure live, for putting the bowl back by hand: a window with the
  overhead picture, the outline of where the bowl stood (`bench/bowl_ref_20261209.png`) and how far and
  which way to move it; says when it is within 1 mm. Needs ROS and the overhead camera running; on the
  desktop over ssh it needs `DISPLAY` and `XAUTHORITY` of the logged-in session. `--frames` runs it on
  still pictures without ROS.
- `policy_start_map.py --panel "<heading>=<csv>[,<csv>@old]" ... --out fig.png`: where on the mat a policy
  works: block starts drawn as the overhead camera sees the mat, each at its heading, coloured by outcome,
  one panel per condition, from the CSVs of `tools/sim_policy_eval.py --csv` and of the real-arm trials
  (`@old`: positions read through the camera pose of before 9 Dec). `--heading-out` adds the share
  delivered against how the block lay (E23).
- `policy_grasp_attempts.py <traj.npz> [--demos <repo_id> --demo-starts <csv>]`: where the jaws are when a
  policy closes them in the sim (`sim_policy_eval.py --traj`): height over the mat, place and angle against
  the block, by outcome, beside where the model's jaws stand at the demonstrations' real grasps (E23).
- `first_chunk_aim.py <checkpoint> <repo_id> --starts <csv>`: the first 100 actions a policy plans from one
  look, from each episode's real first frame and from the sim's rendering of the same moment (and with
  one camera's picture swapped): when it moves off, whether it closes the jaws before looking again,
  and where the commands have the jaws. No physics (E23).
  `--state-swap 60`: real frames with the joint state of another moment, to see whether the policy takes
  the arm's pose from the pictures or from the state (E24).
- `policy_timeline.py --panel "<heading>=<traj.npz>" ... --out fig.png`: what the arm does over a trial,
  one column per run: the jaws' height, their distance from the block and the gripper, every trial and
  the median (E24).
- `sim_twin_check.py <twin repo_id>`: a dataset made by `tools/sim_replay_dataset.py` against the real
  episodes it was replayed from, as stored: frame counts, actions, joint readings, and contact sheets real
  against sim from the videos (E25). For a set of turned copies (`--turns`, E26) also a map of where the
  blocks start.
- `policy_twin_split.py <twin repo_id> <name>=<csv> ...`: a policy's results at the demonstrated places
  (`sim_policy_eval.py --csv`), split by whether the sim twin of each place was trained on, held out or
  missing (E25).
- `heldout_error.py <checkpoint> <repo_id> [--episodes 9,19,29,39]`: a checkpoint's open-loop action error
  on chosen episodes of one dataset, scored as the trainer scores its held-out frames (E25).
- `jaw_opening.py <folder>`: unloaded jaw opening, real against sim, from overhead photos of the gripper
  held flat.
- `bench/jaw_view.py <out folder>`, `bench/grip_closed.py`: the two scripts that drove the real follower
  for those photos and for the closed-on-nothing reading. Copies of desktop scratch scripts: they import
  `drive.py` from `~/claude-scratch` (joint-space moves checked in MuJoCo first) and are kept here for
  the record of what was run.
- `two_block.py [--plot out.png]`: two identical blocks, one of them meant (E36, first set of 49 scenes):
  per model the right block, the wrong block or neither in the bowl; which block is touched and lifted
  first; the meant block alone against with the other one there; which block a model that is told
  nothing takes.
- `paper_sim.py [--plots <folder>] [--only two|grid|probes]`: the paper's experiments in the sim (E36),
  scored as the paper scores them (correct pick, wrong pick, no pick by which block rises above 5 cm;
  pickup and approach on the 5 x 5 grid; the probes), mean and spread over training runs, from the
  files `outputs/two_block/pq.sh` leaves. `paper_sim_plots.py` draws its figures.
