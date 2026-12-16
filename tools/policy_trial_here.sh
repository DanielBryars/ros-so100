#!/bin/bash
# One trial of a policy on the real arm with the block, or the two blocks, where they lie (put there by hand).
#   tools/policy_trial_here.sh <tag> <name>=<checkpoint> [<x,y> | white | orange]
# Which block is meant: roughly where it lies (m; the candidate nearest to it is told) or its colour; needed with two
# blocks on the mat. With one block it may be left out. Same steps and settings as a trial of tools/policy_eval_places.sh:
# arm home (jaws open) -> picture -> the leader's rest pose through the relay -> a still bench -> relay off -> policy for
# 450 ticks, filmed and logged -> arm home -> picture -> scored. Then parks the follower, torque off (places_end.sh).
# Needs the drivers and cameras running and the leader lying at rest. Says "keep clear" before the arm moves.
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA XDG_RUNTIME_DIR=/run/user/1000
TAG=${1:?tag}; name=${2%%=*}; ck=${2#*=}; MEANT=${3:-}; [ -d "$ck" ] || { echo "no checkpoint $ck"; exit 2; }
source /opt/ros/lyrical/setup.bash; source ~/git/ros-so100/ros2_ws/install/setup.bash
cd ~/git/ros-so100; PY=$HOME/venvs/so100/bin/python
OUT=$HOME/claude-scratch/trial_${TAG}_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"; pre=$OUT/$name
say() { pw-play "$HOME/.cache/so100_cues/$1.wav" 2>/dev/null; }
grab() { (cd ~/claude-scratch && timeout 20 python3 grab_frame.py /overhead_cam/image_raw "$1" > /dev/null 2>&1); }
relay_off() { pkill -TERM -f "ros2 launch so100_lerobot teleop_real"; pkill -TERM -f "so100_sim/teleop_relay"; sleep 1; }
home() { relay_off; timeout 90 "$PY" tools/look_around.py --home 2>&1 | grep -E "something was in the jaws|refused" | sed 's/^/   /'; }
finish() { pkill -TERM -f "so100_lerobot.policy_node"; kill $vid $wv $jl 2>/dev/null; bash ~/claude-scratch/places_end.sh 2>&1 | sed 's/^/   end: /'; }
trap 'echo "stopped"; finish; exit 1' INT TERM
see() {      # picture... -> one line a block: x y yaw_deg long_mm short_mm face colour; last line: bowl <bright pixels in the bowl>. Two pictures: also "moved <share of pixels changed>"
  "$PY" - "$@" <<PYEOF 2>/dev/null
import sys, math, cv2, numpy as np
sys.path.insert(0, 'tools/analysis/bench')
import coord_view as C
f = C.Finder(); im = cv2.imread(sys.argv[1]); r = f.look(im)
for b in r['blobs']:
    if b['why'] is None:
        d = C.P.Detection(b['xy'], b['yaw'], b['uv'], b['area'], (b['mm'][0] * f.ppm / 1000, b['mm'][1] * f.ppm / 1000), upright=b['mm'][1] >= 27)
        print('block %.3f %.3f %.0f %.0f %.0f %s %s' % (*b['xy'], math.degrees(b['yaw']), *b['mm'], f.per.block_face(im, d)[0], b['colour']))
inb = f.per.find_block_in_bowl(im, r['bowl'].xy, 0.10, 0.02 + C.P.DUPLO_HEIGHT) if r['bowl'] else None
print('bowl %d' % (inb.area_px if inb else 0))
if len(sys.argv) > 2:
    print('moved %.5f' % (cv2.absdiff(im, cv2.imread(sys.argv[2])).max(2) > 40).mean())
PYEOF
}
vid=""; wv=""; jl=""
echo "$name -> $OUT"
say "keep clear"; sleep 4
grab "$OUT/first.png"; sleep 1; grab "$OUT/first2.png"; m=$(see "$OUT/first.png" "$OUT/first2.png"); mv=$(echo "$m" | awk '$1=="moved"{print $2}')
echo "$m" | sed 's/^/   now: /'
awk -v v="${mv:-1}" 'BEGIN{exit !(v < 0.01)}' || { echo "something is moving on the bench: not started"; exit 3; }
home
setsid nohup ros2 launch so100_lerobot teleop_real.launch.py > "$OUT/teleop.log" 2>&1 & sleep 6      # the leader's rest pose, where the demonstrations start
for i in $(seq 1 10); do
  grab "${pre}_before.png"; sleep 1; grab "${pre}_before2.png"; s=$(see "${pre}_before.png" "${pre}_before2.png")
  awk -v v="$(echo "$s" | awk '$1=="moved"{print $2}')" 'BEGIN{exit !(v != "" && v < 0.01)}' && break
done
[ -n "$s" ] || { echo "no picture: not started"; finish; exit 3; }
echo "$s" | sed 's/^/   before: /'; nb=$(echo "$s" | grep -c "^block"); inb0=$(echo "$s" | awk '$1=="bowl"{print $2}')
[ "$nb" -ge 1 ] || { echo "no block seen: not started"; finish; exit 3; }
[ "$nb" = 1 ] || [ -n "$MEANT" ] || { echo "$nb blocks and none named: not started"; finish; exit 3; }
read -r bx by byaw <<< "$(echo "$s" | awk -v p="$MEANT" 'BEGIN{split(p,q,",")} $1=="block" && (p !~ /^(white|orange)$/ || $8==p){d = p=="" || $8==p ? 0 : sqrt(($2-q[1])^2+($3-q[2])^2); if (!n++ || d<best) {best=d; l=$2" "$3" "$4}} END{print l}')"
[ -n "$bx" ] || { echo "no block $MEANT seen: not started"; finish; exit 3; }
echo "   told: $bx $by (yaw $byaw)${MEANT:+, the one meant: $MEANT}"
say "hands clear"; sleep 1; relay_off
"$PY" tools/topic_video.py /overhead_cam/image_raw "${pre}_trial.mp4" > /dev/null 2>&1 & vid=$!
"$PY" tools/topic_video.py /wrist_cam/image_raw "${pre}_wrist.mp4" > /dev/null 2>&1 & wv=$!
"$PY" tools/joint_log.py "${pre}_joints.csv" > /dev/null 2>&1 & jl=$!
bash tools/policy.sh real "$ck" -p max_steps:=450 -p log_every:=5.0 -p "target_xy:=$bx,$by" $EXTRA > "${pre}_policy.log" 2>&1 & pol=$!
for i in $(seq 1 90); do grep -q "after [0-9]* ticks" "${pre}_policy.log" && break; kill -0 $pol 2>/dev/null || break; sleep 0.5; done
ticks=$(grep -o "after [0-9]* ticks" "${pre}_policy.log" | awk '{print $2}')
pkill -TERM -f "so100_lerobot.policy_node"; sleep 2; kill $pol $vid $wv $jl 2>/dev/null; wait $vid $wv $jl 2>/dev/null
held=$(awk -F, '$2=="cmd"{c=$8} $2=="state"{s=$8} END{if (c!="" && s!="" && s-c>0.045) printf "%.3f", s}' "${pre}_joints.csv" 2>/dev/null)
home
grab "${pre}_after.png"; a=$(see "${pre}_after.png"); echo "$a" | sed 's/^/   after: /'
echo "$name: ticks ${ticks:-none}${held:+, jaws holding at the end ($held rad): let go by the script}; blocks on the mat $nb -> $(echo "$a" | grep -c "^block"); bright in the bowl $inb0 -> $(echo "$a" | awk '$1=="bowl"{print $2}')"
grep -E "coordinate token|rror" "${pre}_policy.log" | cut -c1-200
finish; echo "trial: done"
