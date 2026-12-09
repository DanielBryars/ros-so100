"""The sim's lighting and camera response ("look") for the offline tools: the class lives in the sim
package, ros2_ws/src/so100_sim/so100_sim/look.py, so that sim_node and these tools render alike."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros2_ws' / 'src' / 'so100_sim'))
from so100_sim.look import LOOKS, Look  # noqa: E402,F401
