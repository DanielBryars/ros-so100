#!/bin/bash
# Hands-free, paired evaluation on the real arm of policies trained on teleoperated episodes (start pose =
# the leader's rest pose): every policy is run at the same block places, and the scripted expert puts the
# block at each place itself, from the bowl or from wherever the last trial left it.
#   tools/policy_eval_places.sh <tag> "<x,y,yaw_deg;x,y,yaw_deg;...>" <name>=<checkpoint> [<name>=<checkpoint> ...]
#   EXTRA="-p n_action_steps:=50" tools/policy_eval_places.sh ...      # extra policy params
#   OUT=<dir> ...                                                      # carry on in the directory of an earlier run
#   TOL_MM=30 ...                                                      # how near its place the block has to lie
#   CORRECT=1 ...                                                      # the expert corrects its put-downs (place_tol; not reliable on the arm yet)
#   ANY_FACE=1 ...                                                     # never try to turn the block
#   FLIPS=1 ...                                                        # how many drops into the bowl to turn a block lying hollow side up
#   WRIST_FILM=1 ...                                                   # film the wrist camera as well (<trial>_wrist.mp4)
#   FIRST=7 LAST=12 ...                                                # only these of the places given; their numbers and the policies' order stay
#                                                                      # as in the whole run (carrying on a run that stopped, with OUT or a new tag)
#   ... <name>=replay:<dir>                                            # in place of a checkpoint: the recorded commands of an episode
#                                                                      # per place, <dir>/p<place>.npy (tools/replay_real.py, tools/analysis/replay_set.py)
# Needs the drivers and cameras running and the leader lying at rest. Nobody has to be at the bench: it says
# "keep clear" before it starts and "hands clear" before every policy run.
# Per place, for each policy (their order alternates from place to place):
#   block to the place (expert with reset_to: out of the bowl, or straight across the table with move_block)
#   -> teleop relay on (the follower goes to the leader's rest pose) -> a still block on the table
#   -> relay off -> policy for 450 ticks (told where the block was just seen, target_xy: only a checkpoint with the coordinate token uses it), filmed from overhead (<prefix>_trial.mp4), joint readings and commands logged (<prefix>_joints.csv) -> arm home
#   -> overhead scoring as policy_eval_teleop.sh.
# held_end in trials.csv: the gripper's reading if the jaws still held something when the policy stopped (empty: nothing).
# The arm lets go where it stands before it goes home, so a block held over the bowl at the last tick counts as
# delivered: count a success with held_end set apart.
# Which face of the block is up is read from the overhead picture (perception.block_face) and written to
# trials.csv and placements.csv: the reset keeps whichever face is up, a policy's drop into the bowl turns
# the block over about half the time, and the demonstrations show studs (47 of 49; E29: 16 of 29 trials
# had started hollow side up before this was checked). A block lying hollow side up is dropped into the
# bowl once more and taken out again, which turns it in about a third of the drops; one on its side until
# it lies flat. No sure way of turning it is known yet: count the studs-up trials.
# The block does not land exactly on its place: 1 to 3 cm off, but within about 1 cm of where it landed
# the last time at that place (10 Dec), so both policies meet it at nearly the same spot, and where it
# really lay is in trials.csv. A put-down farther than TOL_MM from the place is tried once more. Every
# put-down is a row of placements.csv. If the block is still elsewhere the trial is run from where it
# lies (placed = 0), or skipped if it is in the bowl. A block left beside the base, outside the detector's
# usual workspace (x from 0.10 m), is fetched with the workspace widened if the arm can reach it. If the
# overhead camera finds the block nowhere (it can end outside the picture), the wrist camera looks around
# (tools/look_around.py) and the run stops with where it lies, unless that brought it back into view.
# After every trial, and before every look for the block, the arm opens its gripper and goes to the
# expert's home pose: at the rest pose the gripper hides a block lying under it, and the relay closing the
# jaws there once carried the block off (10 Dec).
# Every wait is bounded. Leaves the follower holding at the home pose: park it afterwards.
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA XDG_RUNTIME_DIR=/run/user/1000
TAG=${1:?tag}; PLACES=${2:?places}; shift 2; POL=("$@"); [ ${#POL[@]} -ge 1 ] || { echo "no policies given"; exit 2; }
source /opt/ros/lyrical/setup.bash; source ~/git/ros-so100/ros2_ws/install/setup.bash
cd ~/git/ros-so100
PY=$HOME/venvs/so100/bin/python
OUT=${OUT:-$HOME/claude-scratch/places_eval_${TAG}_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
CSV=$OUT/trials.csv; TOL_MM=${TOL_MM:-30}
PTOL=0.0; [ "${CORRECT:-0}" = 1 ] && PTOL=$(awk -v t="$TOL_MM" 'BEGIN{printf "%.4f", 0.8*t/1000}')      # the expert corrects to a little inside the tolerance
WIDE="0.0,0.44,-0.36,0.35"      # the mat in the overhead picture, from the base outward (x0,x1,y0,y1)
[ -f "$OUT/placements.csv" ] || echo "place,policy,go,how,target_x,target_y,target_yaw_deg,put_downs,block_x,block_y,block_yaw_deg,miss_mm,face_up" > "$OUT/placements.csv"
[ -f "$CSV" ] || echo "place,policy,target_x,target_y,target_yaw_deg,placed,block_x,block_y,block_yaw_deg,after_on_table,in_bowl_px_before,in_bowl_px_after,ticks,face_up,held_end,success" > "$CSV"
say() { for w in "$@"; do pw-play "$HOME/.cache/so100_cues/$w.wav" 2>/dev/null; done; }
grab() { (cd ~/claude-scratch && timeout 20 python3 grab_frame.py /overhead_cam/image_raw "$1" > /dev/null 2>&1); }
score() {      # picture [workspace x0,x1,y0,y1] -> block x, y, yaw on the table (- if none), the bright pixels in the bowl, and the face that is up (studs | hollow | side | unclear)
  "$PY" - "$1" "${2:-}" <<PYEOF 2>/dev/null | grep -v -i warn
import sys, math
sys.path.insert(0, 'ros2_ws/src/so100_expert')
import cv2
from so100_expert.perception import Perception, Camera, DUPLO_HEIGHT
per = Perception(Camera('ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
img = cv2.imread(sys.argv[1]); bowl = per.find_bowl(img)
if sys.argv[2]:
    w = [float(v) for v in sys.argv[2].split(',')]; per.workspace = ((w[0], w[1]), (w[2], w[3]))
blk = per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
inb = per.find_block_in_bowl(img, bowl.xy, 0.10, 0.02 + DUPLO_HEIGHT) if bowl else None
print('%s %s %s %s %s' % (*((round(float(blk.xy[0]), 3), round(float(blk.xy[1]), 3), round(math.degrees(blk.yaw))) if blk else ('-', '-', '-')), inb.area_px if inb else 0, per.block_face(img, blk)[0] if blk else '-'))
PYEOF
}
look() { local f=$1 w=${2:-}; rm -f "$f"; grab "$f"; set -- $(score "$f" "$w"); BX=${1:--}; BY=${2:--}; BYAW=${3:--}; INB=${4:-0}; FACE=${5:--}; }
relay_off() { pkill -TERM -f "ros2 launch so100_lerobot teleop_real"; pkill -TERM -f "so100_sim/teleop_relay"; sleep 1; }
relay_on() { setsid nohup ros2 launch so100_lerobot teleop_real.launch.py > "$OUT/teleop.log" 2>&1 & sleep 4; }
home() { relay_off; "$PY" tools/look_around.py --home 2>&1 | grep -E "something was in the jaws|refused" | sed 's/^/   /'; }      # mat clear of the arm, nothing left in the jaws
expert() { timeout 300 tools/expert.sh real -p bowl_floor_z:=0.02 "$@" 2>&1 | grep -v -i "warning:" | sed -E "s/^\[(INFO|WARN)\] \[[0-9.]+\] \[expert\]: //" | cut -c1-220; }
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
put_block() {      # x y yaw file-prefix -> 0: the block lies within TOL_MM of the place; 1: elsewhere, or in the bowl; 2: nowhere to be seen; 3: seen, but out of the arm's reach. FACE: which face is up
  local x=$1 y=$2 yaw=$3 pre=$4 go=0 tries=0 flips=0 how log miss ws
  while [ $tries -lt 2 ] && [ $go -lt 9 ]; do
    go=$((go+1))
    home
    look "${pre}_at$go.png"; ws=""
    if [ "$BX" = "-" ] && [ "${INB:-0}" -lt 1000 ]; then      # not where blocks usually lie: beside the base?
      look "${pre}_at$go.png" "$WIDE"; ws="-p workspace:=[$WIDE]"
      [ "$BX" = "-" ] && return 2
      echo "   block outside the usual workspace at $BX $BY"
    fi
    if [ "$BX" != "-" ]; then      # on the table: straight to the place
      how=move; log=${pre}_move$go.log
      echo "   block on the table at $BX $BY: across the table to the place"
      expert -p episodes:=1 -p move_block:=true -p "reset_to:=[$x, $y, $yaw]" -p place_tol:=$PTOL -p place_tries:=1 -p place_yaw_tol_deg:=25.0 $ws -p save_images:="${pre}_move$go" > "$log"
    else
      how=reset; log=${pre}_reset$go.log
      expert -p episodes:=0 -p robot_reset:=true -p "reset_to:=[$x, $y, $yaw]" -p place_tol:=$PTOL -p place_tries:=1 -p place_yaw_tol_deg:=25.0 -p save_images:="${pre}_reset$go" > "$log"
    fi
    grep -E "block lies at|FAILED|slipped|out of reach|cannot be reached|19 mm side" "$log" | cut -c1-150 | sed 's/^/   /'
    # Out of reach ends the run: on 13 Dec a trial was run with the block 0.47 m from the pan axis (placed 0), and every
    # trial after it would have been run the same way
    grep -q "cannot be reached" "$log" && return 3
    look "${pre}_put$go.png"
    if [ "$BX" = "-" ]; then tries=$((tries+1)); continue; fi      # still in the bowl, beside the base, or gone: the next go finds out which
    miss=$(awk -v a="$BX" -v b="$BY" -v x="$x" -v y="$y" 'BEGIN{printf "%.0f", 1000*sqrt((a-x)^2+(b-y)^2)}')
    echo "$pi,$name,$go,$how,$x,$y,$yaw,$(grep -c "block put down" "$log"),$BX,$BY,$BYAW,$miss,$FACE" >> "$OUT/placements.csv"
    echo "   block at $BX $BY yaw $BYAW: $miss mm from the place, $FACE up"
    if [ "$FACE" != studs ] && [ "${ANY_FACE:-0}" != 1 ]; then
      # The reset keeps whichever face is up and the demonstrations show studs (47 of 49, E29). A drop into the
      # bowl from 14 cm turns the block now and then: studs up after 5 of 15 drops on 10 Dec. Hollow side up
      # gets FLIPS drops and is then left (the face goes into trials.csv); on its side, up to four in all
      if { [ "$FACE" = hollow ] && [ $flips -ge "${FLIPS:-1}" ]; } || [ $flips -ge 4 ]; then
        echo "   left $FACE up after $flips drops into the bowl"
      else
        flips=$((flips+1)); echo "   $FACE up: into the bowl again to turn it (drop $flips)"
        expert -p episodes:=1 -p place_z:=0.0 -p bowl_drop_z:=0.14 -p closed_on_air:=-0.08 -p save_images:="${pre}_drop$flips" > "${pre}_drop$flips.log"
        grep -E "FAILED" "${pre}_drop$flips.log" | cut -c1-150 | sed 's/^/   /'
        continue
      fi
    fi
    [ "$miss" -le "$TOL_MM" ] && return 0
    tries=$((tries+1))
  done
  return 1
}
find_lost() {      # directory -> 0 if the overhead camera sees the block again afterwards (it lay under the arm)
  relay_off
  echo "   block neither on the table nor in the bowl: looking around with the wrist camera"
  "$PY" tools/look_around.py "$1" 2>&1 | grep -E "^seen|^nothing|refused|no joint" | head -4 | sed 's/^/   /'
  look "$1/overhead.png" "$WIDE"
  [ "$BX" != "-" ] || [ "${INB:-0}" -ge 1000 ]
}
vid=""
trap 'pkill -TERM -f "so100_lerobot.policy_node"; [ -n "$vid" ] && kill $vid $jl 2>/dev/null; exit' INT TERM
IFS=';' read -ra PL <<< "$PLACES"
n=${#POL[@]}
FIRST=${FIRST:-1}; LAST=${LAST:-${#PL[@]}}
echo "evaluating ${POL[*]%%=*} at ${#PL[@]} places$([ $FIRST -gt 1 ] || [ $LAST -lt ${#PL[@]} ] && echo " (places $FIRST to $LAST only)") -> $OUT"
say "keep clear"; sleep 3
pi=0
for P in "${PL[@]}"; do
  pi=$((pi+1)); [ $pi -lt $FIRST ] && continue; [ $pi -gt $LAST ] && break
  IFS=',' read -r tx ty tyaw <<< "$P"
  tx=$(awk -v v="$tx" 'BEGIN{printf "%.4f", v}'); ty=$(awk -v v="$ty" 'BEGIN{printf "%.4f", v}'); tyaw=$(awk -v v="$tyaw" 'BEGIN{printf "%.1f", v}')
  for k in $(seq 0 $((n-1))); do
    j=$(( (k + pi - 1) % n )); name=${POL[$j]%%=*}; ck=${POL[$j]#*=}; pre=$OUT/p${pi}_$name
    echo "== place $pi ($tx, $ty, yaw $tyaw), $name"
    put_block "$tx" "$ty" "$tyaw" "$pre"; r=$?
    if [ $r = 2 ] && find_lost "${pre}_lost"; then put_block "$tx" "$ty" "$tyaw" "$pre"; r=$?; fi
    if [ $r = 2 ]; then echo "   the block is out of the overhead picture: stopping"; say "i cannot see the block"; break 2; fi
    if [ $r = 3 ]; then echo "   the block is out of the arm's reach: stopping"; say "i cannot see the block"; break 2; fi
    placed=$([ $r = 0 ] && echo 1 || echo 0)
    relay_on; sleep 2      # the leader's rest pose, where the demonstrations start
    if ! still_block "${pre}_before.png"; then
      if [ "${INB:-0}" -ge 1000 ]; then
        echo "   the block is still in the bowl: $name at place $pi skipped"; echo "$pi,$name,$tx,$ty,$tyaw,0,,,,,,,,,," >> "$CSV"; continue
      fi
      echo "   block found neither on the table nor in the bowl: stopping"; say "i cannot see the block"; break 2
    fi
    bx=$BX; by=$BY; byaw=$BYAW; inb0=$INB; bface=$FACE
    echo "   block at $bx $by yaw $byaw, $bface up (placed $placed)"
    say "hands clear"; sleep 1
    relay_off
    "$PY" tools/topic_video.py /overhead_cam/image_raw "${pre}_trial.mp4" > /dev/null 2>&1 & vid=$!
    "$PY" tools/joint_log.py "${pre}_joints.csv" > /dev/null 2>&1 & jl=$!      # readings and commands, every message
    wv=""; if [ "${WRIST_FILM:-0}" = 1 ]; then "$PY" tools/topic_video.py /wrist_cam/image_raw "${pre}_wrist.mp4" > /dev/null 2>&1 & wv=$!; fi
    if [ "${ck#replay:}" != "$ck" ]; then      # not a policy: the recorded commands of an episode, one file per place
      # the films and the joint log start first: sent while they start up, the commands stalled for up to 0.36 s (11 Dec)
      ( sleep 1.5; exec "$PY" -u tools/replay_real.py "${ck#replay:}/p${pi}.npy" ) > "${pre}_policy.log" 2>&1 & pol=$!
    else
      bash tools/policy.sh real "$ck" -p max_steps:=450 -p log_every:=5.0 -p "target_xy:=$bx,$by" $EXTRA > "${pre}_policy.log" 2>&1 & pol=$!
    fi
    for i in $(seq 1 90); do grep -q "after [0-9]* ticks" "${pre}_policy.log" && break; kill -0 $pol 2>/dev/null || break; sleep 0.5; done
    ticks=$(grep -o "after [0-9]* ticks" "${pre}_policy.log" | awk '{print $2}')
    pkill -TERM -f "so100_lerobot.policy_node"; sleep 2      # the film runs on a moment: where the block comes to rest
    kill $pol 2>/dev/null      # a replay ends by itself; nothing may still be sending when the arm goes home
    kill $vid $jl $wv 2>/dev/null; wait $vid $jl $wv 2>/dev/null; vid=""; jl=""
    # The jaws when the trial stops: a reading that stays above the last command is a hold (a rim or the thin side 0.03 to
    # 0.08 rad, across the block about 0.12, along its 64 mm about 0.50). home opens the jaws where they stand, so a
    # block held over the bowl falls into it after the trial: success as before, held_end tells (11 Dec)
    held=$(awk -F, '$2=="cmd"{c=$8} $2=="state"{s=$8} END{if (c!="" && s!="" && s-c>0.045) printf "%.3f", s}' "${pre}_joints.csv" 2>/dev/null)
    home      # scored with the arm out of the way: at the rest pose the gripper hides a block lying under it, and the relay shut the jaws on one (10 Dec)
    look "${pre}_after.png"
    on_table=$([ "$BX" = "-" ] && echo 0 || echo 1); gain=$(( ${INB:-0} - ${inb0:-0} ))
    if [ "$on_table" = 0 ] && [ "$gain" -ge 300 ]; then ok=1; else ok=0; fi
    echo "$pi,$name,$tx,$ty,$tyaw,$placed,$bx,$by,$byaw,$on_table,$inb0,${INB:-0},${ticks:-},$bface,$held,$ok" >> "$CSV"
    echo "   $name at place $pi: $([ $ok = 1 ] && echo SUCCESS || echo FAIL)  after: $BX $BY $BYAW $INB  ticks ${ticks:-none}${held:+  jaws holding at the end ($held rad): let go by the script}"
  done
done
say "all done"
for j in $(seq 0 $((n-1))); do name=${POL[$j]%%=*}; echo "$name: $(awk -F, -v p="$name" 'NR>1 && $2==p && $NF==1' "$CSV" | wc -l) of $(awk -F, -v p="$name" 'NR>1 && $2==p && $7!=""' "$CSV" | wc -l)"; done
cat "$CSV"
