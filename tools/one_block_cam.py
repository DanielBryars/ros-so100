#!/usr/bin/env python3
"""The two cameras as if only one of two blocks were on the bench: for the scripted expert, which knows one white block.

    tools/one_block_cam.py orange      # the orange block is shown white, the white one dark like the mat
    tools/one_block_cam.py white       # the white block as it is, the orange one dark

Publishes /one_block/overhead/image_raw and /one_block/wrist/image_raw from the real cameras' pictures. Only for
putting blocks back (tools/two_block_trials.py); the policies get the cameras' own pictures.
"""
import sys

import cv2
import numpy as np

ORANGE = ((3, 110, 60), (22, 255, 255))      # as coord_view.ORANGE_HSV, darker as well: the block's sides and the dim wrist picture


def only(bgr, meant, wrist=False):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); out = bgr.copy()
    orange = cv2.inRange(hsv, np.array(ORANGE[0]), np.array(ORANGE[1]))
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))      # glints on the studs
    if not wrist:      # the lamp's glare on a side face is no longer orange (17 Dec): what lies inside the outline of an orange patch is the block
        # patches up to about 14 px apart are one block: a glare band across the studs splits it in two (21 Dec)
        n, lab = cv2.connectedComponents(cv2.dilate(orange, np.ones((15, 15), np.uint8)))
        for i in range(1, n):
            pts = np.argwhere((lab == i) & (orange > 0))[:, ::-1].astype(np.int32)
            if len(pts) == 0:
                continue
            w, h = pts.max(0) - pts.min(0) + 1
            if 150 <= len(pts) <= 4000 and max(w, h) < 90:
                cv2.fillConvexPoly(orange, cv2.convexHull(pts), 255)
    orange = orange > 0
    if meant == 'white':
        out[cv2.dilate(orange.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (20, 20, 20)
        return out
    # all that could pass for a white block goes dark: overhead as the detector's limits, in the wrist picture as find_block_wrist's
    white = (hsv[..., 2] >= 90) & (hsv[..., 1] <= 170) if wrist else (hsv[..., 2] >= 130) & (hsv[..., 1] <= 110)
    out[white] = (20, 20, 20)
    v = np.clip(hsv[..., 2].astype(np.float32) * (1.2 if wrist else 1.0), 0, 255).astype(np.uint8)
    out[orange] = np.repeat(v[..., None], 3, 2)[orange]
    return out


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    meant = sys.argv[1]; assert meant in ('white', 'orange')
    rclpy.init(); node = rclpy.create_node('one_block_cam')

    def relay(src, dst, wrist):
        pub = node.create_publisher(Image, dst, qos_profile_sensor_data)

        def on(m):
            a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
            b = only(a if m.encoding == 'bgr8' else cv2.cvtColor(a, cv2.COLOR_RGB2BGR), meant, wrist)
            o = Image(); o.header = m.header; o.height, o.width, o.encoding, o.step = m.height, m.width, 'bgr8', m.width * 3; o.data = b.tobytes(); pub.publish(o)
        node.create_subscription(Image, src, on, qos_profile_sensor_data)
    relay('/overhead_cam/image_raw', '/one_block/overhead/image_raw', False); relay('/wrist_cam/image_raw', '/one_block/wrist/image_raw', True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
