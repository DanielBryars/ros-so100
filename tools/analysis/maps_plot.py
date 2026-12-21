"""E38 explainer figures from outputs/vit_probe/maps_<run>.npz (vit_angle_probe.py maps T14 T10):
docs/figures/e38_token_maps.png       per token, how well the block's turn can be read from that one token (median over the
                                      500 held-out pictures, by offset from the block), drawn on one held-out picture, with
                                      that token's guess for this picture as a stick; vACT+ against plain ACT, backbone
                                      output against transformer encoder output
docs/figures/e38_decoder_attention.png where the decoder looks in the overhead picture (its attention, mean over the 100
                                      queries), same picture
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'ros2_ws/src/so100_expert'))
from so100_expert.perception import Camera  # noqa: E402

OUT = REPO / 'outputs' / 'vit_probe'
ims = np.load(OUT / 'probe_images.npy', mmap_mode='r'); lab = np.load(OUT / 'probe_labels.npy')
cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
MODELS = [('T14', 'vACT+ (ViT-B/16 + coordinate)'), ('T10', 'plain ACT (ResNet-18)')]
INK, INK2, CAR = '#10131a', '#5b6170', '#c1121f'
READ = LinearSegmentedColormap.from_list('read', ['#0b4f8a', '#6f9cc4', '#ffffff00'])     # dark blue = readable, clear = chance


def cells(G):
    """token centre and size in the 640 x 480 picture"""
    if tuple(G) == (14, 14):
        return 16 * 640 / 224, 16 * 480 / 224
    return 32.0, 32.0


def img_dir(x, y, h):
    """the direction (image, radians) of a world heading h at (x, y) on the mat"""
    p0 = cam.project([x, y, 0.0096]); p1 = cam.project([x + 0.02 * math.cos(h), y + 0.02 * math.sin(h), 0.0096])
    return math.atan2(p1[1] - p0[1], p1[0] - p0[0])


def token_maps():
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    for row, (run, name) in enumerate(MODELS):
        d = np.load(OUT / ('maps_%s.npz' % run)); ex = int(d['example']); x, y, h, u, v = lab[ex]; G = d['grid']; R = int(d['R']); r0, c0 = d['cell'][ex]
        cw, ch = cells(G)
        for col, st in enumerate(('backbone', 'encoder')):
            a = axs[row, col]; a.imshow(ims[ex]); a.set_xlim(0, 640); a.set_ylim(480, 0); a.axis('off')
            err, guess = d['err_' + st], d['guess_' + st]
            for dr in range(-R, R + 1):
                for dc in range(-R, R + 1):
                    r, c = r0 + dr, c0 + dc; e = err[dr + R, dc + R]
                    if not (0 <= r < G[0] and 0 <= c < G[1]) or not np.isfinite(e):
                        continue
                    cx, cy = (c + .5) * cw, (r + .5) * ch
                    a.add_patch(plt.Rectangle((c * cw, r * ch), cw, ch, color=READ(min(e, 45) / 45), lw=0, alpha=.75))
                    g = guess[dr + R, dc + R]
                    if np.isfinite(g):
                        ang = img_dir(x, y, g); L = 0.36 * min(cw, ch)
                        a.plot([cx - L * math.cos(ang), cx + L * math.cos(ang)], [cy - L * math.sin(ang), cy + L * math.sin(ang)], color='white', lw=2.6, solid_capstyle='round')
                        a.plot([cx - L * math.cos(ang), cx + L * math.cos(ang)], [cy - L * math.sin(ang), cy + L * math.sin(ang)], color=INK, lw=1.2, solid_capstyle='round')
            ang = img_dir(x, y, h); L = 30
            a.plot([u - L * math.cos(ang), u + L * math.cos(ang)], [v - L * math.sin(ang), v + L * math.sin(ang)], color=CAR, lw=2.5)
            n15 = int((err < 15).sum())
            a.set_title('%s, %s\n%d of %d tokens within 15° (the block\'s own: %.1f°)'
                        % (name.split(' (')[0], 'backbone output' if st == 'backbone' else 'ACT encoder output', n15, int(np.isfinite(err).sum()), err[R, R]), fontsize=14, color=INK, loc='left')
    fig.tight_layout(); fig.savefig(REPO / 'docs/figures/e38_token_maps.png', dpi=100)


def attention():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8))
    for a, (run, name) in zip(axs, MODELS):
        d = np.load(OUT / ('maps_%s.npz' % run)); ex = int(d['example']); x, y, h, u, v = lab[ex]; G = d['grid']; cw, ch = cells(G)
        A = d['example_attn']; sh = d['attn_shares'][2000:].mean(0); blk = d['attn_block3x3'][2000:].mean()
        g = ims[ex].mean(2, keepdims=True).repeat(3, 2) / 255; a.imshow(0.35 + 0.45 * g); a.imshow(A, extent=(0, G[1] * cw, G[0] * ch, 0), cmap=LinearSegmentedColormap.from_list('att', ['#ffffff00', '#c1121fee']), vmin=np.percentile(A, 5), vmax=np.percentile(A, 99), interpolation='nearest')
        a.add_patch(plt.Circle((u, v), 38, fill=False, color='white', lw=1.5, ls='--'))
        a.set_xlim(0, 640); a.set_ylim(480, 0); a.axis('off')
        a.set_title('%s\nattention on the block\'s 3 x 3 tokens: %.1f %% (even: %.1f %%)'
                    % (name, 100 * blk, 100 * sh[1] * 9 / (G[0] * G[1])), fontsize=14, color=INK, loc='left')
        print(run, 'shares 1-d %.4f overhead %.3f wrist %.3f block %.4f' % (*sh, blk))
    fig.tight_layout(); fig.savefig(REPO / 'docs/figures/e38_decoder_attention.png', dpi=100)


token_maps(); attention()
