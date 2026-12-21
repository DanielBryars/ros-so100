"""Where the jaws point at the first closing against the block's heading, per model, from E36's closed-loop sim runs
(one block alone; outputs/two_block/closings_backbone/closings_sim_<run>_<a|b>.csv, made by closing_points.py sim).
The block's heading is recovered as jaw heading - turn - 90 (closing_points.measure). Prints, per model, the circular
correlation of the doubled angles (1: the jaws follow the block, 0: they ignore it), the median off square and the
share within 15 deg; draws docs/figures/e38_jaws_follow_block.png (docs/experiments.md E38).

  PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/jaws_follow_block.py
"""
import csv
import glob
import math

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

O = 'outputs/two_block/closings_backbone'
MODELS = [('ResNet-18, plain ACT (T10)', ['T10', 'T10b', 'T10s2', 'T10s3'], True), ('ResNet-18 + coordinate, one block (T16)', ['T16s1', 'T16s2', 'T16s3'], False),
          ('ResNet-18 + coordinate, two blocks (T19)', ['T19s1', 'T19s2', 'T19s3'], True), ('plain ACT, two blocks (T17)', ['T17s1', 'T17s2', 'T17s3'], False),
          ('vACT+: ViT + coordinate, one block (T14)', ['T14s1', 'T14s2', 'T14s3'], True), ('vACT+: ViT + coordinate, two blocks (T18)', ['T18s1', 'T18s2', 'T18s3'], True)]


def load(tags):
    bh, jh, ok, tn = [], [], [], []
    for t in tags:
        for w in 'ab':
            for f in glob.glob('%s/closings_sim_%s_%s.csv' % (O, t, w)):
                for r in csv.DictReader(open(f)):
                    if r['closing'] != '1':
                        continue
                    j = float(r['jaw_heading_deg']); u = float(r['turn_deg'])
                    bh.append((j - u - 90) % 180); jh.append(j % 180); ok.append(r['success'] == '1'); tn.append(abs(u))
    return np.array(bh), np.array(jh), np.array(ok), np.array(tn)


def circ_corr(a, b):
    sa = np.sin(a - np.angle(np.exp(1j * a).mean())); sb = np.sin(b - np.angle(np.exp(1j * b).mean()))
    return float((sa * sb).sum() / math.sqrt((sa ** 2).sum() * (sb ** 2).sum()))


def main():
    fig, ax = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True); k = 0
    BL, OR, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
    for name, tags, draw in MODELS:
        bh, jh, ok, tn = load(tags); c = circ_corr(np.radians(2 * jh), np.radians(2 * bh) + math.pi)
        print('%-44s closings %4d  follows the block %.2f  off square median %4.1f deg, within 15 deg %3.0f %%' % (name, len(bh), c, np.median(tn), 100 * (tn < 15).mean()))
        if not draw:
            continue
        a = ax.flat[k]; k += 1; x = np.array([0, 90])
        a.plot(x, x + 90, '--', color=INK2, lw=1); a.plot(x + 90, x, '--', color=INK2, lw=1)
        a.scatter(bh[~ok], jh[~ok], s=9, c=OR, alpha=.55, lw=0, label='not delivered'); a.scatter(bh[ok], jh[ok], s=9, c=BL, alpha=.55, lw=0, label='delivered')
        a.set_title('%s\nfollows the block %.2f, off square median %.0f deg, n=%d' % (name, c, np.median(tn), len(bh)), fontsize=10, color=INK, loc='left')
        a.set_xlim(0, 180); a.set_ylim(0, 180); a.set_xticks(range(0, 181, 45)); a.set_yticks(range(0, 181, 45)); a.grid(color='#e6e6e6', lw=.6); a.set_axisbelow(True)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            a.spines[s].set_color('#bbbbbb')
        a.tick_params(colors=INK2, labelsize=9)
    for a in ax[1]:
        a.set_xlabel("block's heading, deg", color=INK2)
    for a in ax[:, 0]:
        a.set_ylabel("jaws' heading at the first closing, deg", color=INK2)
    ax[0, 0].legend(loc='upper left', fontsize=9, frameon=False, markerscale=2)
    fig.suptitle("Sim, one block alone, closed loop (E36's runs): dashed = jaws square across the block", fontsize=11, color=INK, x=0.02, ha='left')
    fig.tight_layout(); fig.savefig('docs/figures/e38_jaws_follow_block.png', dpi=110)


if __name__ == '__main__':
    main()
