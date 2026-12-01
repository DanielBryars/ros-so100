#!/bin/bash
# Record teleop episodes into a LeRobot dataset from the real arm or the sim.
#
#   tools/record.sh real  "Pick up the Duplo block and place it in the bowl"  [repo_id] [extra ros params...]
#   tools/record.sh sim   "Pick up the Duplo block and place it in the bowl"  [repo_id]
#
# real: expects dual_arm.launch.py drive:=true, cameras.launch.py and teleop_real.launch.py running.
# sim:  expects so100_sim sim.launch.py (teleop:=true to drive it from the leader).
# Keys in this terminal: SPACE start/save, d discard, q finish. Dataset goes to
# $HF_LEROBOT_HOME/<repo_id> (default ~/.cache/huggingface/lerobot/<repo_id>).
set -e
BACKEND=${1:?real|sim}; TASK=${2:-"Pick up the Duplo block and place it in the bowl"}; REPO=${3:-}
shift $(( $# >= 3 ? 3 : $# ))
WS=$(cd "$(dirname "$0")/.." && pwd)/ros2_ws
PY=${SO100_PYTHON:-$HOME/venvs/so100/bin/python}
source /opt/ros/${ROS_DISTRO:-lyrical}/setup.bash
source "$WS/install/setup.bash"
case "$BACKEND" in
  real) P=(-p state_topic:=/follower/joint_states -p action_topic:=/follower/joint_command -p robot_type:=so100_follower
           -p "cameras:=['overhead_cam:/overhead_cam/image_raw','wrist_cam:/wrist_cam/image_raw']") ;;
  sim)  P=(-p state_topic:=/joint_states -p action_topic:=/joint_command -p robot_type:=so100_sim
           -p "cameras:=['overhead_cam:/overhead_cam/image_rect','wrist_cam:/wrist_cam/image_rect']") ;;
  *) echo "backend must be real or sim"; exit 2 ;;
esac
[ -n "$REPO" ] && P+=(-p "repo_id:=$REPO")
exec "$PY" -u -m so100_lerobot.recorder_node --ros-args -p "task:=$TASK" "${P[@]}" "$@"
