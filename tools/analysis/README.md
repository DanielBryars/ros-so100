One-off analysis scripts behind `docs/experiments.md` E16 and E17 (why a policy trained on the real arm
fails in the sim, and what was measured on the arm about it). Run from the repo root with the Windows training venv (mujoco, lerobot, torch, scipy); they
have the dataset root `F:/lerobot_data/danbhf/so100_real_teleop_v0_clean` and the T7 checkpoint written
in. The maintained tools are `tools/sim_replay.py`, `sim_gap.py`, `sim_look.py`, `sim_look_fit.py`,
`sim_plate.py` and `sim_policy_eval.py`.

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
- `jaw_opening.py <folder>`: unloaded jaw opening, real against sim, from overhead photos of the gripper
  held flat.
- `bench/jaw_view.py <out folder>`, `bench/grip_closed.py`: the two scripts that drove the real follower
  for those photos and for the closed-on-nothing reading. Copies of desktop scratch scripts: they import
  `drive.py` from `~/claude-scratch` (joint-space moves checked in MuJoCo first) and are kept here for
  the record of what was run.
