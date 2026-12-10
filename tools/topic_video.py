#!/usr/bin/env python3
"""Record a camera topic to an mp4 until interrupted (Ctrl-C or SIGTERM): what happened during a policy trial.

  tools/topic_video.py /overhead_cam/image_raw trial.mp4 [--fps 10]

Frames are taken at the given rate (the latest picture each time), so the film plays at real speed."""
import argparse, signal, time
import numpy as np
import cv2
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('topic')
    ap.add_argument('out')
    ap.add_argument('--fps', type=float, default=10.0)
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node('topic_video')
    last = [None]
    node.create_subscription(Image, a.topic, lambda m: last.__setitem__(0, m), qos_profile_sensor_data)
    stop = [False]
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.__setitem__(0, True))
    writer, n, t_next = None, 0, time.time()
    while not stop[0]:
        try:
            rclpy.spin_once(node, timeout_sec=0.02)
        except Exception:
            break
        if last[0] is None or time.time() < t_next:
            continue
        t_next += 1.0 / a.fps
        m = last[0]
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (m.width, m.height))
        writer.write(img)
        n += 1
    if writer is not None:
        writer.release()
    print('%d frames -> %s' % (n, a.out))


if __name__ == '__main__':
    main()
