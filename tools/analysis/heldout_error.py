"""Open-loop action error of a checkpoint on chosen episodes of one dataset, scored as the trainer scores its
held-out frames (train_act.validate: eval mode, latent at the prior mean, mean absolute error over the whole
planned chunk, in degrees). The trainer reports one number over all its datasets; this reads a run trained on
several datasets one dataset at a time, and any checkpoint on any dataset.

    python tools/analysis/heldout_error.py <checkpoint> <repo_id> [--episodes 9,19,29,39] [--samples 512]

--samples frames evenly spaced over the chosen episodes, as the trainer picks them (0: every frame).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools' / 'training'))
from act_io import load_act  # noqa: E402
from train_act import validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('checkpoint'); ap.add_argument('repo')
    ap.add_argument('--episodes', default='9,19,29,39'); ap.add_argument('--samples', type=int, default=512)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post = load_act(a.checkpoint, dev); fps = LeRobotDatasetMetadata(a.repo).fps
    delta = {'action': [i / fps for i in range(policy.config.chunk_size)]}; delta.update({k: [0.0] for k in policy.config.input_features})
    ds = LeRobotDataset(a.repo, delta_timestamps=delta)
    eps = [int(e) for e in a.episodes.split(',')]; frames = np.where(np.isin(np.array(ds.hf_dataset['episode_index']), eps))[0]
    pick = frames if a.samples <= 0 else frames[np.linspace(0, len(frames) - 1, min(a.samples, len(frames))).astype(int)]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, pick.tolist()), batch_size=8, shuffle=False, num_workers=0)
    with torch.no_grad():      # the action scale the checkpoint normalises with: what its postprocessor does to 1 against 0
        std = (post(torch.ones(1, 6, device=dev)) - post(torch.zeros(1, 6, device=dev))).squeeze(0).double().cpu().numpy()
    l1, deg, per_joint = validate(policy, pre, loader, torch.device(dev), False, std)
    print('%s on %s episodes %s: %d of %d frames scored' % (a.checkpoint, a.repo, eps, len(pick), len(frames)))
    print('l1 %.4f   mean %.2f deg   per joint %s deg' % (l1, deg, np.round(per_joint, 1)))


if __name__ == '__main__':
    main()
