#!/bin/bash
# Hands-free, paired evaluation on the real arm of policies trained on teleoperated episodes (start pose =
# the leader's rest pose): every policy is run at the same block places, and the scripted expert puts the
# block at each place itself, from the bowl or from wherever the last trial left it.
#   tools/policy_eval_places.sh <tag> "<x,y,yaw_deg;x,y,yaw_deg;...>" <name>=<checkpoint> [<name>=<checkpoint> ...]
#   EXTRA="-p n_action_steps:=50" tools/policy_eval_places.sh ...      # extra policy params
#   OUT=<dir> ...                                                      # carry on in the directory of an earlier run
# Needs the drivers and cameras running and the leader lying at rest. Nobody has to be at the bench: it says
# "keep clear" before it starts and "hands clear" before every policy run.
# Per place, for each policy (their order alternates from place to place):
#   block to the place (expert: table -> bowl if it lies on the table, then bowl -> place with reset_to)
#   -> teleop relay on (the follower goes to the leader's rest pose) -> a still block on the table
#   -> relay off -> policy for 450 ticks -> relay on -> overhead scoring as policy_eval_teleop.sh.
# Putting the block down is tried twice. If it still fails, the trial is run from where the block lies
# (placed = 0), or skipped if the block is in the bowl. The run stops if the block is found neither on the
# table nor in the bowl. Every wait is bounded. Leaves the relay on and the follower at the leader's rest
# pose: stop the relay and park the follower afterwards.
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA XDG_RUNTIME_DIR=/run/user/1000
TAG=${1:?tag}; PLACES=${2:?places}; shift 2; POL=("$@"); [ ${#POL[@]} -ge 1 ] || { echo "no policies given"; exit 2; }
source /opt/ros/lyrical/setup.bash; source ~/git/ros-so100/ros2_ws/install/setup.bash
cd ~/git/ros-so100
PY=$HOME/venvs/so100/bin/python
OUT=${OUT:-$HOME/claude-scratch/places_eval_${TAG}_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
CSV=$OUT/trials.csv
[ -f "$CSV" ] || echo "place,policy,target_x,target_y,target_yaw_deg,placed,block_x,block_y,block_yaw_deg,after_on_table,in_bowl_px_before,in_bowl_px_after,ticks,success" > "$CSV"
say() { for w in "$@"; do pw-play "$HOME/.cache/so100_cues/$w.wav" 2>/dev/null; done; }
grab() { (cd ~/claude-scratch && timeout 20 python3 grab_frame.py /overhead_cam/image_raw "$1" > /dev/null 2>&1); }
score() {      # -> block x, y, yaw on the table (- if none) and the bright pixels in the bowl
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
look() { local f=$1; rm -f "$f"; grab "$f"; set -- $(score "$f"); BX=${1:--}; BY=${2:--}; BYAW=${3:--}; INB=${4:-0}; }
relay_off() { pkill -TERM -f "ros2 launch so100_lerobot teleop_real"; pkill -TERM -f "so100_sim/teleop_relay"; sleep 1; }
relay_on() { setsid nohup ros2 launch so100_lerobot teleop_real.launch.py > "$OUT/teleop.log" 2>&1 & sleep 4; }
expert() { timeout 240 tools/expert.sh real -p bowl_floor_z:=0.02 "$@" 2>&1 | grep -v -i "warning:" | sed -E "s/^\[(INFO|WARN)\] \[[0-9.]+\] \[expert\]: //" | cut -c1-220; }
still_block() {      # 0 once the block is seen twice within 5 mm on the table, 1 after about 40 s without
  local prev="" i
  for i in $(seq 1 16); do
    look "$1"
    if [ "$BX" != "-" ] && [ -n "$prev" ] && awk -v a="$BX" -v b="$BY" -v p="$prev" 'BEGIN{split(p,q," "); exit !((a-q[1])^2+(b-q[2])^2 < 0.005^2)}'; then return 0; fi
    [ "$BX" != "-" ] && prev="$BX $BY" || prev=""
    sleep 1.5
  done
  return 1
}
put_block() {      # x y yaw file-prefix -> 0 if the expert reports the block put down at the place
  local x=$1 y=$2 yaw=$3 pre=$4 go
  relay_off
  for go in 1 2; do
    look "${pre}_at$go.png"
    if [ "$BX" != "-" ]; then      # on the table: into the bowl first, the expert's ordinary episode
      echo "   block on the table at $BX $BY: into the bowl first"
      expert -p episodes:=1 -p save_images:="${pre}_pick$go" > "${pre}_pick$go.log"
      grep -E "episode 0 (SUCCESS|FAILED)" "${pre}_pick$go.log" | cut -c1-140 | sed 's/^/   /'
    fi
    expert -p episodes:=0 -p robot_reset:=true -p "reset_to:=[$x, $y, $yaw]" -p save_images:="${pre}_reset$go" > "${pre}_reset$go.log"
    grep -E "reset: block put down|reset FAILED" "${pre}_reset$go.log" | cut -c1-140 | sed 's/^/   /'
    grep -q "reset: block put down" "${pre}_reset$go.log" && return 0
  done
  return 1
}
trap 'pkill -TERM -f "so100_lerobot.policy_node"; sleep 1; pgrep -f "so100_sim/teleop_relay" > /dev/null || relay_on; exit' INT TERM
IFS=';' read -ra PL <<< "$PLACES"
n=${#POL[@]}
echo "evaluating ${POL[*]%%=*} at ${#PL[@]} places -> $OUT"
say "keep clear"; sleep 3
pi=0
for P in "${PL[@]}"; do
  pi=$((pi+1)); IFS=',' read -r tx ty tyaw <<< "$P"
  tx=$(awk -v v="$tx" 'BEGIN{printf "%.4f", v}'); ty=$(awk -v v="$ty" 'BEGIN{printf "%.4f", v}'); tyaw=$(awk -v v="$tyaw" 'BEGIN{printf "%.1f", v}')
  for k in $(seq 0 $((n-1))); do
    j=$(( (k + pi - 1) % n )); name=${POL[$j]%%=*}; ck=${POL[$j]#*=}; pre=$OUT/p${pi}_$name
    echo "== place $pi ($tx, $ty, yaw $tyaw), $name"
    placed=1; put_block "$tx" "$ty" "$tyaw" "$pre" || placed=0
    relay_on; sleep 2      # the leader's rest pose, where the demonstrations start
    if ! still_block "${pre}_before.png"; then
      if [ "${INB:-0}" -ge 1000 ]; then
        echo "   the block is still in the bowl: $name at place $pi skipped"; echo "$pi,$name,$tx,$ty,$tyaw,0,,,,,,,," >> "$CSV"; continue
      fi
      echo "   block found neither on the table nor in the bowl: stopping"; say "i cannot see the block"; break 2
    fi
    bx=$BX; by=$BY; byaw=$BYAW; inb0=$INB
    echo "   block at $bx $by yaw $byaw (placed $placed)"
    say "hands clear"; sleep 1
    relay_off
    bash tools/policy.sh real "$ck" -p max_steps:=450 -p log_every:=5.0 $EXTRA > "${pre}_policy.log" 2>&1 &
    for i in $(seq 1 90); do grep -q "after [0-9]* ticks" "${pre}_policy.log" && break; kill -0 $! 2>/dev/null || break; sleep 0.5; done
    ticks=$(grep -o "after [0-9]* ticks" "${pre}_policy.log" | awk '{print $2}')
    pkill -TERM -f "so100_lerobot.policy_node"; sleep 1
    relay_on
    look "${pre}_after.png"
    on_table=$([ "$BX" = "-" ] && echo 0 || echo 1); gain=$(( ${INB:-0} - ${inb0:-0} ))
    if [ "$on_table" = 0 ] && [ "$gain" -ge 300 ]; then ok=1; else ok=0; fi
    echo "$pi,$name,$tx,$ty,$tyaw,$placed,$bx,$by,$byaw,$on_table,$inb0,${INB:-0},${ticks:-},$ok" >> "$CSV"
    echo "   $name at place $pi: $([ $ok = 1 ] && echo SUCCESS || echo FAIL)  after: $BX $BY $BYAW $INB  ticks ${ticks:-none}"
  done
done
say "all done"
for j in $(seq 0 $((n-1))); do name=${POL[$j]%%=*}; echo "$name: $(awk -F, -v p="$name" 'NR>1 && $2==p && $NF==1' "$CSV" | wc -l) of $(awk -F, -v p="$name" 'NR>1 && $2==p && $7!=""' "$CSV" | wc -l)"; done
cat "$CSV"
