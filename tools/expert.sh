#!/bin/bash
# Run the scripted pick-and-place expert against the real follower or the sim.
#
#   tools/expert.sh real [extra ros params...]      # e.g. -p episodes:=20 -p record:=true -p variation:=0.5
#   tools/expert.sh sim  [extra ros params...]
#   tools/expert.sh real -p dry_run:=true            # detect and plan only, nothing moves
#
# real: expects dual_arm.launch.py drive:=true and cameras.launch.py; with record:=true also
#       tools/record.sh real "<task>" <repo_id> running in another terminal.
# sim:  expects so100_sim sim.launch.py. The sim container is not blue, so its position is given.
set -e
BACKEND=${1:?real|sim}; shift || true
WS=$(cd "$(dirname "$0")/.." && pwd)/ros2_ws
PY=${SO100_PYTHON:-$HOME/venvs/so100/bin/python}
source /opt/ros/${ROS_DISTRO:-lyrical}/setup.bash
source "$WS/install/setup.bash"
case "$BACKEND" in
  real) P=(-p use_camera_info:=false -p speed:=1.0 -p carry_speed:=0.8 -p image_topic:=/overhead_cam/image_raw -p state_topic:=/follower/joint_states   # speeds need the driver's max_velocity raised (dual_arm.launch.py max_velocity:=1.5)
           -p command_topic:=/follower/joint_command -p enable_service:=/follower/enable) ;;
  sim)  P=(-p image_topic:=/overhead_cam/image_rect -p wrist_topic:=/wrist_cam/image_rect -p state_topic:=/joint_states
           -p command_topic:=/joint_command -p "enable_service:=''" -p "bowl_xy:=[0.263, -0.1675]" -p bowl_radius:=0.08
           -p bowl_drop_z:=0.10 -p bowl_pitch_deg:=0.0 -p sag_per_m:=0.0 -p reset_service:=/sim/reset -p truth_topic:=/sim/target_truth
           -p camera_model:=scene -p load_guard:=0.0 -p bowl_floor_z:=0.004 -p speed:=0.8 -p carry_speed:=0.6) ;;   # speeds chosen before the sim had the driver's velocity cap (sim.launch.py max_velocity, 1.5 rad/s)
  *) echo "backend must be real or sim"; exit 2 ;;
esac
exec "$PY" -u -m so100_expert.expert_node --ros-args "${P[@]}" "$@"
