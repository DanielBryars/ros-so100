#!/usr/bin/env python3
"""Reload a train_act.py checkpoint the way the policy node will and predict on dataset frames.

    ~/venvs/so100/bin/python tools/training/check_checkpoint.py outputs/train/<run>/final [--frames 0,60,120]

Prints the recorded state, recorded action and predicted action (all radians) side by side, so a
unit or feature-order mistake shows up before the policy ever drives the arm. The prediction is
the first action of a fresh chunk for each frame (`policy.reset()` between frames).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from act_io import load_act, load_metadata  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint')
    p.add_argument('--frames', default='0,60,120', help='dataset frame indices to predict on')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dataset', default='', help='dataset to take frames from (default: the first the checkpoint was trained on)')
    args = p.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = load_metadata(args.checkpoint)
    policy, pre, post = load_act(args.checkpoint, args.device)
    repo = args.dataset or meta['dataset_repo_id'].split(',')[0]   # a multi-dataset run names them comma-separated
    root = meta.get('dataset_root') if (meta.get('dataset_root') and not args.dataset) else None
    if not root:   # local cache, never the hub
        import os
        root = str(Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot')) / repo)
    ds = LeRobotDataset(repo, root=root)
    print(f"checkpoint step {meta['step']} on {meta['dataset_repo_id']} ({len(ds)} frames), commit {meta['ros_so100_commit']}")
    print(f"units: {meta['units']}")
    print(f"state names: {meta['state_names']}")
    np.set_printoptions(precision=3, suppress=True, floatmode='fixed')
    for i in (int(x) for x in args.frames.split(',')):
        if i >= len(ds):
            continue
        frame = ds[i]
        obs = {k: v.unsqueeze(0) for k, v in frame.items() if k.startswith('observation.')}
        obs['task'] = [frame['task']]
        policy.reset()
        with torch.no_grad():
            a = post(policy.select_action(pre(obs))).squeeze(0).cpu().numpy()
        print(f"frame {i}: state     {frame['observation.state'].numpy()}")
        print(f"          action    {frame['action'].numpy()}")
        print(f"          predicted {a}   |err| {np.abs(a - frame['action'].numpy()).max():.3f} rad")


if __name__ == '__main__':
    main()
