"""Open-loop action error of a checkpoint on chosen episodes of one dataset, scored as the trainer scores its
held-out frames (train_act.validate: eval mode, latent at the prior mean, mean absolute error over the whole
planned chunk, in degrees). The trainer reports one number over all its datasets; this reads a run trained on
several datasets one dataset at a time, and any checkpoint on any dataset.

    python tools/analysis/heldout_error.py <checkpoint> <repo_id> [--episodes 9,19,29,39] [--samples 512] [--per-episode]

--samples frames evenly spaced over the chosen episodes, as the trainer picks them (0: every frame).
--per-episode scores each episode on its own (--samples frames of each) and prints one line of their means.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools' / 'training'))
from act_io import load_act, load_metadata  # noqa: E402
from train_act import WithCoord, frame_coords, validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('checkpoint'); ap.add_argument('repo')
    ap.add_argument('--episodes', default='9,19,29,39'); ap.add_argument('--samples', type=int, default=512)
    ap.add_argument('--per-episode', action='store_true')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post = load_act(a.checkpoint, dev); fps = LeRobotDatasetMetadata(a.repo).fps
    feats = LeRobotDatasetMetadata(a.repo).features
    delta = {'action': [i / fps for i in range(policy.config.chunk_size)]}; delta.update({k: [0.0] for k in policy.config.input_features if k in feats})
    ds = LeRobotDataset(a.repo, delta_timestamps=delta)
    eps = [int(e) for e in a.episodes.split(',')]; of = np.array(ds.hf_dataset['episode_index'])
    coord = load_metadata(a.checkpoint).get('coord')
    if coord:      # the coordinate token: each episode's block place, as the trainer gives it (tools/training/block_xy.json)
        import json
        spans = [(0, int(e), int(np.where(of == e)[0][0]), int(np.where(of == e)[0][-1]) + 1) for e in np.unique(of)]
        ds = WithCoord(ds, frame_coords(json.loads((REPO / 'tools' / 'training' / coord['file']).read_text()), spans, [a.repo], len(ds)))
    with torch.no_grad():      # the action scale the checkpoint normalises with: what its postprocessor does to 1 against 0
        std = (post(torch.ones(1, 6, device=dev)) - post(torch.zeros(1, 6, device=dev))).squeeze(0).double().cpu().numpy()

    def score(which):
        frames = np.where(np.isin(of, which))[0]
        pick = frames if a.samples <= 0 else frames[np.linspace(0, len(frames) - 1, min(a.samples, len(frames))).astype(int)]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, pick.tolist()), batch_size=8, shuffle=False, num_workers=0)
        return validate(policy, pre, loader, torch.device(dev), False, std), len(pick), len(frames)

    if a.per_episode:
        means = []
        for e in eps:
            (l1, deg, per_joint), n, m = score([e]); means.append(deg)
            print('episode %3d: %d of %d frames   l1 %.4f   mean %.2f deg   per joint %s deg' % (e, n, m, l1, deg, np.round(per_joint, 1)))
        print('%s on %s, mean deg per episode %s: %s' % (a.checkpoint, a.repo, eps, ' '.join('%.2f' % d for d in means)))
        return
    (l1, deg, per_joint), n, m = score(eps)
    print('%s on %s episodes %s: %d of %d frames scored' % (a.checkpoint, a.repo, eps, n, m))
    print('l1 %.4f   mean %.2f deg   per joint %s deg' % (l1, deg, np.round(per_joint, 1)))


if __name__ == '__main__':
    main()
