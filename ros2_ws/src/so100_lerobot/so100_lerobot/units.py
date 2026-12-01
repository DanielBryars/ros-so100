"""The one place where radians on the wire become the thesis's normalised units, and back.

Topics carry calibrated radians in the model's joint convention (scenes/so100_with_wrist_cam.xml,
ros2_ws/src/so100_description/urdf/so100.urdf, zero = the printed jig's pose). LeRobot datasets
and the ACT policy use the thesis convention instead: each arm joint mapped linearly from its
limits onto -100..100 and the gripper onto 0..100. Both the recorder and the policy node go
through these two functions, so a dataset recorded from the sim and one recorded from the real
arm mean the same thing.

The limits are the model's joint ranges (the scene's actuator ctrlrange and the URDF limits are
the same numbers; tools/vr/vr_common.py carries the same SIM_ACTION_LOW/HIGH). They differ from
the thesis repo's lerobot_robot_sim constants only in wrist_roll, which there is still the
upstream -2.74385..2.84121: that model rolled the gripper 2.79 deg at zero (a calibration
artefact removed here on 23 Nov 2026) and the limits moved with it. Same span, so the same
normalised value is 1.7 units apart between the two conventions on that joint only.
"""
import numpy as np

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
LOW = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.79253, -0.17453], dtype=np.float64)
HIGH = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.79253, 1.74533], dtype=np.float64)
GRIPPER = JOINTS.index('gripper')

# Feature names inside the dataset's observation.state / action vectors (LeRobot convention).
FEATURE_NAMES = [j + '.pos' for j in JOINTS]


def radians_to_normalized(radians):
    """(6,) radians in JOINTS order -> (6,) float32: joints -100..100, gripper 0..100. Not clamped."""
    t = (np.asarray(radians, dtype=np.float64) - LOW) / (HIGH - LOW)
    out = t * 200.0 - 100.0
    out[GRIPPER] = t[GRIPPER] * 100.0
    return out.astype(np.float32)


def normalized_to_radians(normalized):
    """(6,) normalised -> (6,) float64 radians. Not clamped."""
    n = np.asarray(normalized, dtype=np.float64)
    t = (n + 100.0) / 200.0
    t[GRIPPER] = n[GRIPPER] / 100.0
    return LOW + t * (HIGH - LOW)


def ordered_positions(msg):
    """Positions of a sensor_msgs/JointState in JOINTS order, or None if a joint is missing or NaN."""
    by_name = dict(zip(msg.name, msg.position))
    try:
        q = np.array([by_name[j] for j in JOINTS], dtype=np.float64)
    except KeyError:
        return None
    return None if np.any(np.isnan(q)) else q
