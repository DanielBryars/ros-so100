#!/bin/bash
# Scored evaluation of a checkpoint on the real arm: N trials of (expert puts the block somewhere
# random -> policy runs for max_steps -> overhead detector scores). Appends one line per trial to
# the CSV and keeps before/after frames and logs.
#
#   tools/policy_eval.sh <checkpoint> <trials> [out_dir] [extra policy -p params]
#
# A trial is a success when the block is gone from the table and a block-sized blob is inside the
# bowl afterwards. The expert's reset (`expert.sh real -p episodes:=0 -p robot_reset:=true`) takes
# the block out of the bowl and puts it down at a random spot and heading; if the block is already
# on the table (after a failed trial) it stays where it is. Needs the driver and cameras running.
CK=${1:?checkpoint}; N=${2:-5}; OUT=${3:-$HOME/claude-scratch/policy_eval_$(date +%Y%m%d_%H%M%S)}; shift 3 2>/dev/null || shift $#
source /opt/ros/lyrical/setup.bash; source "$(dirname "$0")/../ros2_ws/install/setup.bash"
cd "$(dirname "$0")/.."
PY=${SO100_PYTHON:-$HOME/venvs/so100/bin/python}
mkdir -p "$OUT"
CSV=$OUT/trials.csv
[ -f "$CSV" ] || echo "trial,block_x,block_y,block_yaw_deg,block_px,upright,bowl_x,bowl_y,after_on_table,in_bowl_px_before,in_bowl_px_after,success" > "$CSV"

score() {   # score <frame.png> -> "x y yaw px upright | bowl_x bowl_y | in_bowl_px"
  "$PY" - "$1" <<EOF 2>/dev/null | grep -v -i warn
import sys, math
sys.path.insert(0, 'ros2_ws/src/so100_expert')
import cv2
from so100_expert.perception import Perception, Camera, DUPLO_HEIGHT
per = Perception(Camera('ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
img = cv2.imread(sys.argv[1]); bowl = per.find_bowl(img)
blk = per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
inb = per.find_block_in_bowl(img, bowl.xy, 0.10, 0.02 + DUPLO_HEIGHT) if bowl else None
print('%s %s %s %s %s | %s %s | %s' % (
    *((round(float(blk.xy[0]), 3), round(float(blk.xy[1]), 3), round(math.degrees(blk.yaw)), blk.area_px, int(blk.upright)) if blk else ('', '', '', '', '')),
    *((round(float(bowl.xy[0]), 3), round(float(bowl.xy[1]), 3)) if bowl else ('', '')),
    inb.area_px if inb else ''))
EOF
}

grab() { (cd ~/claude-scratch && timeout 20 python3 grab_frame.py /overhead_cam/image_raw "$1" > /dev/null 2>&1); }

echo "evaluating $CK, $N trials -> $OUT"
for t in $(seq 1 "$N"); do
  echo "== trial $t: reset"
  timeout 240 tools/expert.sh real -p episodes:=0 -p robot_reset:=true -p bowl_floor_z:=0.02 -p save_images:="$OUT/reset$t" 2>&1 \
    | grep -E "reset:|reset [0-9]+ FAILED|waiting:" | sed -E "s/^\[(INFO|WARN)\] \[[0-9.]+\] \[expert\]: //" | cut -c1-140
  pkill -f "python3.*so100_expert.expert_node" 2>/dev/null
  sleep 2
  grab "$OUT/before$t.png"; B=$(score "$OUT/before$t.png")
  echo "   before: $B"
  echo "== trial $t: policy"
  timeout 75 bash tools/policy.sh real "$CK" -p max_steps:=1200 -p log_every:=5.0 "$@" > "$OUT/policy$t.log" 2>&1
  grep -E "max_steps|stopped|rror" "$OUT/policy$t.log" | sed -E "s/^\[(INFO|WARN|ERROR)\] \[[0-9.]+\] \[policy\]: //" | cut -c1-120
  sleep 2
  grab "$OUT/after$t.png"; A=$(score "$OUT/after$t.png")
  echo "   after:  $A"
  bx=$(echo "$B" | awk -F'|' '{print $1}' | awk '{print $1","$2","$3","$3","$4","$5}' | awk -F, '{print $1","$2","$3","$5","$6}')
  bowl=$(echo "$B" | awk -F'|' '{print $2}' | awk '{print $1","$2}')
  before_on_table=$(echo "$B" | awk -F'|' '{print $1}' | awk '{print ($1!="")?1:0}')
  on_table=$(echo "$A" | awk -F'|' '{print $1}' | awk '{print ($1!="")?1:0}')
  inb0=$(echo "$B" | awk -F'|' '{print $3}' | tr -d ' '); inb=$(echo "$A" | awk -F'|' '{print $3}' | tr -d ' ')
  gain=$(( ${inb:-0} - ${inb0:-0} ))
  # valid only if the block was on the table to begin with; success = gone from the table and the
  # bowl's block-sized blob grew by a good part of a block (the bowl's own highlight passes as ~1300 px)
  if [ "$before_on_table" = "0" ]; then ok=invalid; elif [ "$on_table" = "0" ] && [ "$gain" -ge 300 ]; then ok=1; else ok=0; fi
  echo "$t,$bx,$bowl,$on_table,${inb0:-0},${inb:-0},$ok" >> "$CSV"
  echo "   trial $t: $( [ "$ok" = 1 ] && echo SUCCESS || ( [ "$ok" = invalid ] && echo "INVALID (no block on the table before)" || echo FAIL ) )"
done
echo "== done"; cat "$CSV"
echo "successes: $(awk -F, 'NR>1 && $NF==1' "$CSV" | wc -l) of $(awk -F, 'NR>1 && $NF!="invalid"' "$CSV" | wc -l) valid trials ($(awk -F, 'NR>1 && $NF=="invalid"' "$CSV" | wc -l) invalid)"
