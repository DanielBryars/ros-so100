#!/bin/bash
# Scored evaluation on the real arm of a policy trained on teleoperated episodes (start pose = the
# leader's rest pose). Needs the drivers, cameras and teleop_real.launch.py running, the leader at rest.
#   tools/policy_eval_teleop.sh <checkpoint> <trials> <tag> [extra policy params]
#   RESET=expert tools/policy_eval_teleop.sh ...     # the scripted expert takes the block out of the bowl
# Per trial: block reset (by hand after "reset the block", or by the expert) -> waits for a still block
# on the table -> "hands clear" -> teleop relay off -> policy for 450 ticks -> teleop relay on again
# (the follower returns to the leader's rest pose) -> overhead scoring as in policy_eval.sh.
# If the expert cannot get the block out it says "i cannot see the block" until someone puts it on the table.
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA XDG_RUNTIME_DIR=/run/user/1000
CK=${1:?checkpoint}; N=${2:-10}; TAG=${3:-T7}; shift 3 2>/dev/null || shift $#
EXTRA=("$@")
source /opt/ros/lyrical/setup.bash; source ~/git/ros-so100/ros2_ws/install/setup.bash
cd ~/git/ros-so100
PY=$HOME/venvs/so100/bin/python
OUT=$HOME/claude-scratch/teleop_eval_${TAG}_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
CSV=$OUT/trials.csv; [ -f "$CSV" ] || echo "trial,block_x,block_y,block_yaw_deg,after_on_table,in_bowl_px_before,in_bowl_px_after,ticks,success" > "$CSV"
say() { for w in "$@"; do pw-play "$HOME/.cache/so100_cues/$w.wav" 2>/dev/null; done; }
grab() { (cd ~/claude-scratch && timeout 20 python3 grab_frame.py /overhead_cam/image_raw "$1" > /dev/null 2>&1); }
score() {
  "$PY" - "$1" <<PYEOF 2>/dev/null | grep -v -i warn
import sys, math
sys.path.insert(0, 'ros2_ws/src/so100_expert')
import cv2
from so100_expert.perception import Perception, Camera, DUPLO_HEIGHT
per = Perception(Camera('ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
img = cv2.imread(sys.argv[1]); bowl = per.find_bowl(img)
blk = per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
inb = per.find_block_in_bowl(img, bowl.xy, 0.10, 0.02 + DUPLO_HEIGHT) if bowl else None
print('%s %s %s %s' % (*((round(float(blk.xy[0]), 3), round(float(blk.xy[1]), 3), round(math.degrees(blk.yaw))) if blk else ('-', '-', '-')), inb.area_px if inb else 0))
PYEOF
}
relay_off() { pkill -TERM -f "ros2 launch so100_lerobot teleop_real"; pkill -TERM -f "so100_sim/teleop_relay"; sleep 1; }
relay_on() { setsid nohup ros2 launch so100_lerobot teleop_real.launch.py > "$OUT/teleop.log" 2>&1 & sleep 4; }
trap 'pkill -TERM -f "so100_lerobot.policy_node"; sleep 1; pgrep -f "so100_sim/teleop_relay" > /dev/null || relay_on; exit' INT TERM
echo "evaluating $CK, $N trials -> $OUT"
for t in $(seq 1 "$N"); do
  if [ "$RESET" = expert ]; then   # the scripted expert takes the block out of the bowl and puts it somewhere random
    relay_off
    timeout 240 tools/expert.sh real -p episodes:=0 -p robot_reset:=true -p bowl_floor_z:=0.02 -p save_images:="$OUT/reset$t" 2>&1       | grep -E "reset:|reset [0-9]+ FAILED" | sed -E "s/^\[(INFO|WARN)\] \[[0-9.]+\] \[expert\]: //" | cut -c1-140
    pkill -f "python3.*so100_expert.expert_node" 2>/dev/null
    relay_on; sleep 2      # back to the leader's rest pose, where the demonstrations start
  else
    say "reset the block"; sleep 6
  fi
  prev=""; tries=0
  while :; do
    grab "$OUT/before$t.png"; B=$(score "$OUT/before$t.png"); set -- $B
    if [ "$1" != "-" ] && [ -n "$prev" ] && awk -v a="$1" -v b="$2" -v p="$prev" 'BEGIN{split(p,q," "); exit !((a-q[1])^2+(b-q[2])^2 < 0.005^2)}'; then break; fi
    [ "$1" != "-" ] && prev="$1 $2" || prev=""
    tries=$((tries+1)); [ $((tries % 8)) = 0 ] && say "i cannot see the block"
    sleep 1.5
  done
  echo "== trial $t: block at $1 $2 yaw $3"
  say "hands clear"; sleep 1
  relay_off
  bash tools/policy.sh real "$CK" -p max_steps:=450 -p log_every:=5.0 "${EXTRA[@]}" > "$OUT/policy$t.log" 2>&1 &
  for i in $(seq 1 90); do grep -q "after [0-9]* ticks" "$OUT/policy$t.log" && break; kill -0 $! 2>/dev/null || break; sleep 0.5; done
  ticks=$(grep -o "after [0-9]* ticks" "$OUT/policy$t.log" | awk '{print $2}')
  pkill -TERM -f "so100_lerobot.policy_node"; sleep 1
  relay_on
  grab "$OUT/after$t.png"; A=$(score "$OUT/after$t.png"); set -- $B; bx=$1; by=$2; byaw=$3; inb0=$4; set -- $A
  on_table=$([ "$1" = "-" ] && echo 0 || echo 1); gain=$(( ${4:-0} - ${inb0:-0} ))
  if [ "$on_table" = 0 ] && [ "$gain" -ge 300 ]; then ok=1; say "saved $t"; else ok=0; say "not in the bowl"; fi
  echo "$t,$bx,$by,$byaw,$on_table,$inb0,${4:-0},${ticks:-},$ok" >> "$CSV"
  echo "   trial $t: $([ $ok = 1 ] && echo SUCCESS || echo FAIL)  after: $A  ticks ${ticks:-none}"
done
say "all done"
echo "successes: $(awk -F, 'NR>1 && $NF==1' "$CSV" | wc -l) of $N"; cat "$CSV"
