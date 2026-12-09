"""Where is the bowl against a reference overhead image: for putting it back after it was moved.

    python bowl_place.py <reference.png> <live.png> [overlay.png]

The bowl is the largest blue region; an ellipse is fitted to the outline of its convex hull (the block
lying in it is not blue, the hull closes over it). Prints the live centre minus the reference centre in
pixels and millimetres (1.12 mm per pixel at the rim, 0.69 m below the camera at 616 px focal length)
and writes an overlay: the live image with the reference outline (white), the live outline (yellow) and
an arrow from the live centre to where it should be.
Image directions on this bench: up = towards the wooden edge behind the arm, left = the bowl's side.
"""
import sys

import cv2
import numpy as np

MM_PER_PX = 1.12


def bowl(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 70, 50), (125, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 3000:
        return None
    hull = cv2.convexHull(c)
    # resample the hull outline densely so that the fit is not weighted by where its few corners fall
    pts = []
    h = hull[:, 0, :].astype(float)
    for a, b in zip(h, np.roll(h, -1, axis=0)):
        n = max(2, int(np.linalg.norm(b - a)))
        pts += [a + (b - a) * t / n for t in range(n)]
    (cx, cy), (w, hh), ang = cv2.fitEllipse(np.array(pts, np.float32))
    return dict(centre=np.array([cx, cy]), axes=(w, hh), angle=ang, area=cv2.contourArea(hull), ellipse=((cx, cy), (w, hh), ang), hull=h)


def main():
    ref, live = cv2.imread(sys.argv[1]), cv2.imread(sys.argv[2])
    r, l = bowl(ref), bowl(live)
    if r is None:
        sys.exit('no bowl found in the reference image')
    print('reference: centre (%.1f, %.1f) px, axes %.1f x %.1f px' % (*r['centre'], *r['axes']))
    if l is None:
        print('live: no bowl found')
    else:
        d = l['centre'] - r['centre']
        print('live:      centre (%.1f, %.1f) px, axes %.1f x %.1f px' % (*l['centre'], *l['axes']))
        print('offset live - reference: %+.1f px right, %+.1f px down = %.1f mm (%+.1f mm right, %+.1f mm down in the image)' % (
            d[0], d[1], np.linalg.norm(d) * MM_PER_PX, d[0] * MM_PER_PX, d[1] * MM_PER_PX))
        move = -d * MM_PER_PX
        print('to correct: move the bowl %.1f mm %s and %.1f mm %s' % (
            abs(move[1]), 'towards the wooden edge' if move[1] < 0 else 'away from the wooden edge',
            abs(move[0]), 'towards its own side of the mat (away from the arm centreline)' if move[0] < 0 else 'towards the arm centreline'))
    if len(sys.argv) > 3:
        out = live.copy()
        cv2.ellipse(out, r['ellipse'], (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(out, tuple(int(round(v)) for v in r['centre']), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        if l is not None:
            cv2.ellipse(out, l['ellipse'], (0, 255, 255), 1, cv2.LINE_AA)
            if np.linalg.norm(d) > 1.0:
                cv2.arrowedLine(out, tuple(int(round(v)) for v in l['centre']), tuple(int(round(v)) for v in r['centre']), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
            cv2.putText(out, '%.1f mm off' % (np.linalg.norm(d) * MM_PER_PX), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(sys.argv[3], out)
        print('wrote', sys.argv[3])


if __name__ == '__main__':
    main()
