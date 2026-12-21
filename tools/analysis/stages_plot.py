"""docs/figures/e38_angle_by_stage.png from outputs/vit_probe/stages.csv (vit_angle_probe.py stages; docs/experiments.md E38)"""
import csv

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = list(csv.DictReader(open('outputs/vit_probe/stages.csv')))
STAGE = {'backbone at the block': 'backbone\nat the block', 'projection at the block': 'projection\nat the block', 'encoder out at the block': 'encoder out\nat the block',
         'encoder out, overhead mean': 'encoder out\nwhole picture', 'decoder out, 5 steps': 'decoder\nout', 'plan, 100 x 6': 'the plan\n(actions)'}
LINES = [('T16', 'ResNet-18 + coordinate (T16)', '#257de0'), ('T10', 'ResNet-18, plain ACT (T10)', '#00b894'),
         ('T14', 'vACT+: ViT + coordinate (T14)', '#f47230'), ('T15', 'ViT, no coordinate (T15)', '#f2a600')]
INK, INK2 = '#191919', '#666666'
fig, a = plt.subplots(figsize=(10, 5.2)); x = range(len(R))
a.axhline(45, color=INK2, lw=1, ls=':'); a.text(len(R) - 1, 46.5, 'chance (45 deg)', ha='right', fontsize=9, color=INK2)
for k, name, col in LINES:
    y = [float(r['%s_median_deg' % k]) for r in R]
    a.plot(x, y, color=col, lw=2, marker='o', ms=8, mec='white', mew=2, label=name)
a.set_xticks(list(x)); a.set_xticklabels([STAGE[r['stage']] for r in R], fontsize=9, color=INK2)
a.set_ylabel("block's heading read from the stage:\nmedian error, deg (lower = present)", color=INK2); a.set_ylim(0, 50)
a.grid(axis='y', color='#e6e6e6', lw=.6); a.set_axisbelow(True)
for s in ('top', 'right'):
    a.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    a.spines[s].set_color('#bbbbbb')
a.tick_params(colors=INK2)
a.legend(loc='upper left', fontsize=9, frameon=False)
a.set_title("Sim, arm at rest, 500 held-out pictures: where in the policy the block's turn can still be read (linear read-out)", fontsize=10.5, color=INK, loc='left')
fig.tight_layout(); fig.savefig('docs/figures/e38_angle_by_stage.png', dpi=110)
