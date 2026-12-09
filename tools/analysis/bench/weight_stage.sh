#!/bin/bash
# usage: weight_stage.sh <cond>   (w0a | w73 | w146 | w0b)
# Ten shoulder-lift sweeps straight ahead (x 0.18-0.34, twice), then parks the follower with torque off.
# The run-in is 65 mm for x 0.22-0.34 (the touch comes earlier with a weight on) and 45 mm for x 0.18 (the
# sweep's own lowest-part check refuses more there). --press 0.40: the load backstop out of the way of the
# normal stop (0.06 past zero), which with a weight on needs a larger fall from the free level.
export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
source /opt/ros/lyrical/setup.bash; source ~/git/ros-so100/ros2_ws/install/setup.bash
C=$1; OUT=touch9/weight/$C
cd ~/claude-scratch
mkdir -p "$OUT"; rm -f "$OUT/done"
~/venvs/so100/bin/python -u sweep_touch.py "$OUT" weight_${C}_far.txt --press 0.40 --lift 0.065 > "$OUT/run.log" 2>&1
~/venvs/so100/bin/python -u sweep_touch.py "$OUT" weight_${C}_near.txt --press 0.40 --lift 0.045 >> "$OUT/run.log" 2>&1
~/venvs/so100/bin/python park_follower.py > "$OUT/park.log" 2>&1
tail -1 "$OUT/park.log" >> "$OUT/run.log"
touch "$OUT/done"
