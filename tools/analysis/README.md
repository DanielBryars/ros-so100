One-off analysis scripts behind `docs/experiments.md` E16 (why a policy trained on the real arm fails in
the sim). Run from the repo root with the Windows training venv (mujoco, lerobot, torch, scipy); they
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
