#!/usr/bin/env python3
"""Train a vanilla ACT policy on a dataset recorded by so100_lerobot.

    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1
    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --steps 50000 --cameras overhead_cam,wrist_cam
    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --resume outputs/train/so100_pickplace_v1_20261201_120000

Plain lerobot: LeRobotDataset -> ACTPolicy, with lerobot's own pre/post processors doing the
normalisation from the dataset statistics (mean/std). State and action are the radians the
recorder stored; nothing here converts units. Hyperparameters match the thesis baseline
(AdamW 1e-5, weight decay 1e-4, cosine to 1e-7, grad clip 10, chunk 100, batch 8) so a run here
is comparable to the IJCNN vanilla-ACT numbers. The vACT+ variants are not here yet.

Checkpoints: <output_dir>/checkpoint_<step>/ and <output_dir>/final/, each a
`policy.save_pretrained` directory (loadable with `ACTPolicy.from_pretrained`) plus the saved
processors, `training_state.pt` (optimizer, scheduler, step, best loss) and
`training_metadata.json` (dataset, cameras, units, scene, this repo's commit, command line).
"""
import argparse
import copy
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENE = 'scenes/so100_with_wrist_cam.xml'          # the MuJoCo scene the sim backend renders
URDF = 'ros2_ws/src/so100_description/urdf/so100.urdf'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', help='LeRobot repo id, e.g. danbhf/so100_pickplace_v1')
    p.add_argument('--root', default=None, help='dataset root directory (default: ~/.cache/huggingface/lerobot/<repo_id>)')
    p.add_argument('--steps', type=int, default=50000)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--chunk_size', type=int, default=100)
    p.add_argument('--cameras', default=None, help='comma-separated camera names to use (default: all in the dataset)')
    p.add_argument('--output_dir', default=None, help='default: outputs/train/<dataset name>_<timestamp> under the repo')
    p.add_argument('--log_freq', type=int, default=100)
    p.add_argument('--save_freq', type=int, default=5000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--amp', action='store_true', help='bfloat16 autocast for the forward pass (about twice the speed when GPU-bound; validate the checkpoint)')
    p.add_argument('--frame_cache', default=None, help='directory built by frame_cache.py: read pre-decoded frames instead of decoding video')
    p.add_argument('--resume', default=None, help='output dir (or checkpoint dir) to resume from')
    return p.parse_args()


def git_commit():
    try:
        out = subprocess.run(['git', '-C', str(REPO_ROOT), 'describe', '--always', '--dirty'],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def find_checkpoint(path):
    path = Path(path)
    if (path / 'training_state.pt').exists():
        return path
    cands = [d for d in path.iterdir() if d.is_dir() and (d / 'training_state.pt').exists()]
    if not cands:
        sys.exit(f'no checkpoint under {path}')
    return max(cands, key=lambda d: torch.load(d / 'training_state.pt', map_location='cpu', weights_only=False)['step'])


def save_checkpoint(name, output_dir, policy, pre, post, optimizer, scheduler, step, best_loss, metadata):
    d = output_dir / name
    d.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(d))
    pre.save_pretrained(str(d))
    post.save_pretrained(str(d))
    torch.save({'step': step, 'best_loss': best_loss, 'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict()}, d / 'training_state.pt')
    (d / 'training_metadata.json').write_text(json.dumps({**metadata, 'step': step, 'best_loss': best_loss}, indent=2))
    return d


def main():
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    import lerobot

    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # one dataset, or several comma-separated ones trained together (LeRobot's aggregate_datasets
    # produced video files that did not match its own metadata on 3 Dec 2026, so we do not merge)
    repo_ids = [r.strip() for r in args.dataset.split(',') if r.strip()]
    metas = [LeRobotDatasetMetadata(r, root=args.root) for r in repo_ids]
    meta = metas[0]
    total_episodes = sum(m.total_episodes for m in metas)
    total_frames = sum(m.total_frames for m in metas)
    features = dataset_to_policy_features(meta.features)
    output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    input_features = {k: f for k, f in features.items() if k not in output_features}
    if args.cameras:
        keep = {c.strip() for c in args.cameras.split(',')}
        have = {k.split('.')[-1] for k in input_features if k.startswith('observation.images.')}
        if not keep <= have:
            sys.exit(f'cameras {sorted(keep - have)} not in dataset (has {sorted(have)})')
        input_features = {k: f for k, f in input_features.items()
                          if not k.startswith('observation.images.') or k.split('.')[-1] in keep}
    cameras = sorted(k.split('.')[-1] for k in input_features if k.startswith('observation.images.'))
    print(f'dataset {args.dataset}: {total_episodes} episodes, {total_frames} frames, {meta.fps} fps, robot_type {meta.robot_type}')
    print(f'inputs {list(input_features)}  outputs {list(output_features)}')

    cfg = ACTConfig(input_features=input_features, output_features=output_features,
                    chunk_size=args.chunk_size, n_action_steps=args.chunk_size)
    policy = ACTPolicy(cfg).to(device)
    policy.train()
    if len(metas) > 1:
        from lerobot.datasets.compute_stats import aggregate_stats
        stats = aggregate_stats([dict(m.stats) for m in metas])
    else:
        stats = dict(meta.stats)
    pre, post = make_pre_post_processors(cfg, dataset_stats=copy.deepcopy(stats))

    delta_timestamps = {'action': [i / meta.fps for i in range(args.chunk_size)]}
    delta_timestamps.update({k: [0.0] for k in input_features})
    if args.frame_cache:
        from frame_cache import CachedFrames
        dataset = CachedFrames(repo_ids, args.frame_cache, args.chunk_size, set(cameras))
        print(f'frame cache {args.frame_cache}: {len(dataset)} frames')
    elif len(repo_ids) > 1:
        from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset
        dataset = MultiLeRobotDataset(repo_ids, root=args.root, delta_timestamps=delta_timestamps)
    else:
        dataset = LeRobotDataset(args.dataset, root=args.root, delta_timestamps=delta_timestamps)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.num_workers, pin_memory=device.type != 'cpu',
                                         persistent_workers=args.num_workers > 0)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-7)

    start_step, best_loss = 0, float('inf')
    if args.resume:
        ckpt = find_checkpoint(args.resume)
        policy = ACTPolicy.from_pretrained(str(ckpt), config=cfg).to(device)
        policy.train()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-7)
        state = torch.load(ckpt / 'training_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer_state_dict']); scheduler.load_state_dict(state['scheduler_state_dict'])
        start_step, best_loss = state['step'], state.get('best_loss', float('inf'))
        output_dir = ckpt.parent
        print(f'resumed from {ckpt} at step {start_step}')
    else:
        output_dir = Path(args.output_dir) if args.output_dir else \
            REPO_ROOT / 'outputs' / 'train' / f"{repo_ids[0].split('/')[-1]}{'_plus%d' % (len(repo_ids) - 1) if len(repo_ids) > 1 else ''}_{datetime.now():%Y%m%d_%H%M%S}"
    output_dir.mkdir(parents=True, exist_ok=True)

    state_names = meta.features['observation.state'].get('names')
    metadata = {
        'dataset_repo_id': args.dataset, 'dataset_root': str(getattr(dataset, 'root', args.root or '')), 'robot_type': meta.robot_type,
        'fps': meta.fps, 'total_episodes': total_episodes, 'total_frames': total_frames,
        'cameras': cameras,
        'camera_resolutions': {c: list(meta.features['observation.images.' + c]['shape']) for c in cameras},
        'units': 'radians, model joint convention (zero = jig pose); lerobot mean/std normalisation inside the policy processors',
        'state_names': state_names, 'action_names': meta.features['action'].get('names'),
        'action_dim': output_features['action'].shape[0], 'chunk_size': args.chunk_size,
        'model_type': 'act_resnet18', 'lr': args.lr, 'weight_decay': args.weight_decay, 'batch_size': args.batch_size,
        'steps': args.steps, 'seed': args.seed,
        'scene': SCENE, 'urdf': URDF, 'ros_so100_commit': git_commit(), 'lerobot_version': lerobot.__version__,
        'torch_version': torch.__version__, 'command': ' '.join(sys.argv), 'started': datetime.now().isoformat(timespec='seconds'),
    }
    (output_dir / 'training_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'output {output_dir}  params {sum(p.numel() for p in policy.parameters()):,}  device {device}')

    it = iter(loader)
    running, running_kl, n_running, t0 = 0.0, 0.0, 0, time.time()
    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        for k, v in batch.items():      # frame cache: uint8 [B, H, W, C] -> float [B, C, H, W] on the device
            if isinstance(v, torch.Tensor) and v.dtype == torch.uint8 and v.dim() == 4:
                batch[k] = v.permute(0, 3, 1, 2).float().div_(255.0)
        batch = pre(batch)
        if batch['observation.state'].dim() == 3:          # delta_timestamps [0.0] gives [B, 1, D]
            batch['observation.state'] = batch['observation.state'].squeeze(1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp and device.type == 'cuda'):
            loss, out = policy.forward(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optimizer.step(); scheduler.step()
        running += loss.item(); running_kl += float(out.get('kld_loss', 0.0)); n_running += 1

        if step % args.log_freq == 0 or step == args.steps:
            avg = running / n_running
            best_loss = min(best_loss, avg)
            rate = n_running / (time.time() - t0)
            eta = (args.steps - step) / rate / 60 if rate else 0
            print(f'step {step:6d}/{args.steps}  loss {avg:.4f}  kl {running_kl / n_running:.4f}  '
                  f'lr {scheduler.get_last_lr()[0]:.2e}  {rate:.1f} it/s  eta {eta:.0f} min', flush=True)
            running, running_kl, n_running, t0 = 0.0, 0.0, 0, time.time()
        if step % args.save_freq == 0 and step < args.steps:
            d = save_checkpoint(f'checkpoint_{step:06d}', output_dir, policy, pre, post, optimizer, scheduler, step, best_loss, metadata)
            print(f'saved {d}', flush=True)

    d = save_checkpoint('final', output_dir, policy, pre, post, optimizer, scheduler, args.steps, best_loss, metadata)
    print(f'done: best loss {best_loss:.4f}, final checkpoint {d}')


if __name__ == '__main__':
    main()
