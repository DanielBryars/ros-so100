#!/bin/bash
# Hands-free recording: the recorder plus the node that cuts continuous teleoperation into episodes.
#
#   tools/record_auto.sh real [repo_id] [extra auto_episode -p params...]
#   tools/record_auto.sh sim  [repo_id] [...]
#
# Leave the leader at its rest pose while this starts (the rest pose is learned from the first 2 s
# it holds still, unless -p "rest_pose:=[...]" is given). Then repeat: block on the table, hand
# away, wait for the "ready" sound, pick and place, leader back to rest. A chime and the spoken
# count mean saved; the error sound means discarded. Ctrl-C closes the dataset.
# real: expects dual_arm.launch.py drive:=true, cameras.launch.py and teleop_real.launch.py running.
# sim:  expects so100_sim sim.launch.py teleop:=true.
BACKEND=${1:?real|sim}; REPO=${2:-}; shift $(( $# >= 2 ? 2 : $# ))
HERE=$(cd "$(dirname "$0")" && pwd)
source /opt/ros/${ROS_DISTRO:-lyrical}/setup.bash; source "$HERE/../ros2_ws/install/setup.bash"
LOG=${SO100_LOG_DIR:-/tmp}/recorder_auto.log
setsid "$HERE/record.sh" "$BACKEND" "Pick up the Duplo block and place it in the bowl" "$REPO" -p keys:=false -p preroll_s:=1.0 > "$LOG" 2>&1 &
REC=$!
finish() {
  trap - INT TERM EXIT
  kill "$AUTO" 2>/dev/null
  # only if the recorder is still there: a call left waiting would finish the next recorder to appear (8 Dec)
  kill -0 "$REC" 2>/dev/null && timeout 60 ros2 service call /recorder/finish std_srvs/srv/Trigger > /dev/null 2>&1
  grep -E "finished|saved episode" "$LOG" | tail -3
  kill "$REC" 2>/dev/null; pkill -f "so100_lerobot.recorder_node" 2>/dev/null
}
trap finish INT TERM EXIT
echo "recorder log: $LOG"
"${SO100_PYTHON:-$HOME/venvs/so100/bin/python}" -u -m so100_lerobot.auto_episode_node --ros-args -p sim:=$([ "$BACKEND" = sim ] && echo true || echo false) "$@" &
AUTO=$!
wait $AUTO
