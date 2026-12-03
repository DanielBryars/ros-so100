#!/bin/bash
# Run an ACT checkpoint on the real follower or the sim (so100_lerobot/policy_node.py).
#
#   tools/policy.sh real outputs/train/<run>/final [extra ros params...]
#   tools/policy.sh real outputs/train/<run>/final -p dry_run:=true      # predict only, publish /policy/action
#   tools/policy.sh sim  outputs/train/<run>/final
#
# real: expects dual_arm.launch.py drive:=true and cameras.launch.py running.
# sim:  expects so100_sim sim.launch.py running.
# Needs lerobot/torch, so it runs with the venv interpreter (SO100_PYTHON, default ~/venvs/so100/bin/python).
set -e
BACKEND=${1:?real|sim}; CKPT=${2:?checkpoint dir}; shift 2
PY=${SO100_PYTHON:-$HOME/venvs/so100/bin/python}
cd "$(dirname "$0")/.."
source /opt/ros/lyrical/setup.bash 2>/dev/null || true
source ros2_ws/install/setup.bash 2>/dev/null || true
case "$BACKEND" in
  real) P=(-p state_topic:=/follower/joint_states -p command_topic:=/follower/joint_command -p enable_service:=/follower/enable
           -p cameras:=overhead_cam:/overhead_cam/image_raw,wrist_cam:/wrist_cam/image_raw) ;;
  sim)  P=(-p state_topic:=/joint_states -p command_topic:=/joint_command "-p" "enable_service:=''"
           -p cameras:=overhead_cam:/overhead_cam/image_rect,wrist_cam:/wrist_cam/image_rect) ;;
  *) echo "backend must be real or sim"; exit 2 ;;
esac
exec "$PY" -u -m so100_lerobot.policy_node --ros-args -p "checkpoint:=$CKPT" "${P[@]}" "$@"
