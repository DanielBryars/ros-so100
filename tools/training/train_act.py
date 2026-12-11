#!/usr/bin/env python3
"""Train ACT, plain or with the changes of vACT+, on a dataset recorded by so100_lerobot.

    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1
    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --steps 50000 --cameras overhead_cam,wrist_cam
    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --resume outputs/train/so100_pickplace_v1_20261201_120000
    ~/venvs/so100/bin/python tools/training/train_act.py danbhf/so100_pickplace_v1 --backbone vit_b_16 --coord      # vACT+

Plain lerobot: LeRobotDataset -> ACTPolicy, with lerobot's own pre/post processors doing the
normalisation from the dataset statistics (mean/std). State and action are the radians the
recorder stored; nothing here converts units. Hyperparameters match the thesis baseline
(AdamW 1e-5, weight decay 1e-4, cosine to 1e-7, grad clip 10, chunk 100, batch 8) so a run here
is comparable to the IJCNN vanilla-ACT numbers.

vACT+ (the CoRL 2026 submission) is two changes, each its own option so that either can be left out:
--backbone vit_b_16 puts ViT-B/16 patch tokens in place of the ResNet-18 feature map (act_vit.py), and
--coord gives the transformer encoder one more token, the block's place (x, y) on the mat at the start of
the episode, scaled to [-1, 1] over the detector's workspace (act_io.COORD_BOUNDS) and passed through one
linear layer (lerobot's environment-state input; not normalised further). The places come from
block_xy.json beside this file (block_xy.py makes it). Recipe, loss and everything else stay the same.

The paper's two baselines for saying which block is meant, each in place of --coord (act_io.py):
--language puts a frozen SigLIP text embedding of "pick the block on the left" / "... on the right" (the robot's left
is +y; "pick the block" where an episode has one block) through one Linear(768, 512) in the coordinate token's slot;
--marker draws a red disc at the block's pixel in the overhead picture and gives nothing else.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from act_io import COORD_BOUNDS, COORD_KEY, LANGUAGE_FILE, MARKER, draw_marker, normalise_xy, prompt_for  # noqa: E402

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
    p.add_argument('--val_every', type=int, default=10, help='hold out every Nth episode of each dataset for validation (0: train on everything)')
    p.add_argument('--hold', action='append', default=[], help="more held-out episodes, scored with the every-Nth ones: 'repo=3,7' (repo as given or its last path part; repeat the option or join with ';')")
    p.add_argument('--drop', action='append', default=[], help='episodes neither trained on nor scored, same form as --hold')
    p.add_argument('--dataset_weights', default=None, help='share of the training draws taken from each dataset, comma-separated in dataset order (default: by frame count); frames are drawn with replacement')
    p.add_argument('--val_freq', type=int, default=2000, help='steps between validation passes')
    p.add_argument('--val_samples', type=int, default=512, help='held-out frames per validation pass (evenly spaced, the same ones every time)')
    p.add_argument('--no_tensorboard', action='store_true', help='do not write TensorBoard event files to <output_dir>/tb')
    p.add_argument('--resume', default=None, help='output dir (or checkpoint dir) to resume from')
    p.add_argument('--backbone', default='resnet18', choices=['resnet18', 'vit_b_16'], help="image backbone: lerobot's ResNet-18, or ViT-B/16 patch tokens as in vACT+ (act_vit.py)")
    p.add_argument('--coord', action='store_true', help="the coordinate token of vACT+: the block's (x, y) at the start of the episode as one more encoder token")
    p.add_argument('--language', action='store_true', help="the paper's language baseline: a frozen SigLIP embedding of 'pick the block on the left/right' in place of the coordinate")
    p.add_argument('--marker', action='store_true', help="the paper's marker baseline: a disc at the block's pixel in the overhead picture in place of the coordinate")
    p.add_argument('--coord_file', default=str(Path(__file__).with_name('block_xy.json')), help='block places per dataset and episode (block_xy.py)')
    return p.parse_args()


def episode_spans(repo_ids, metas, dataset, frame_cache):
    """[(dataset number, episode, first global frame, last global frame + 1)] in the order the trainer indexes frames."""
    spans, base = [], 0
    for k, m in enumerate(metas):
        if frame_cache:
            ep = dataset.parts[k]['episode']
            for e in np.unique(ep):
                idx = np.where(ep == e)[0]
                spans.append((k, int(e), base + int(idx[0]), base + int(idx[-1]) + 1))
        else:
            eps = m.episodes
            for e, a, b in zip(eps['episode_index'], eps['dataset_from_index'], eps['dataset_to_index']):
                spans.append((k, int(e), base + int(a), base + int(b)))
        base += m.total_frames
    return spans


def episode_lists(texts, repo_ids):
    """['repo=1,2;other=5', ...] -> {dataset number: {episodes}}"""
    out = {}
    for part in (s.strip() for t in texts for s in t.split(';')):
        if not part:
            continue
        name, _, eps = part.partition('=')
        ks = [k for k, r in enumerate(repo_ids) if name.strip() in (r, r.split('/')[-1])]
        if len(ks) != 1:
            sys.exit(f'{name!r} names {len(ks)} of the datasets {repo_ids}')
        out.setdefault(ks[0], set()).update(int(e) for e in eps.split(',') if e.strip())
    return out


@torch.no_grad()
def validate(policy, pre, loader, device, amp, action_std):
    """Held-out action error as the policy is deployed: eval mode, latent at the prior mean.

    Returns (l1 in the training loss's own units and formula, mean absolute error in degrees over
    real (unpadded) actions, the same per joint)."""
    from lerobot.utils.constants import ACTION, OBS_IMAGES
    policy.eval()
    tot, n, err, cnt = 0.0, 0, None, 0.0
    for batch in loader:
        batch = to_device(batch, device)
        batch = pre(batch)
        if batch['observation.state'].dim() == 3:
            batch['observation.state'] = batch['observation.state'].squeeze(1)
        b = dict(batch)
        b[OBS_IMAGES] = [b[k] for k in policy.config.image_features]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp and device.type == 'cuda'):
            hat, _ = policy.model(b)
        valid = ~b['action_is_pad'].unsqueeze(-1)
        e = (b[ACTION] - hat.float()).abs() * valid
        tot += e.mean().item() * len(e); n += len(e)
        s = e.sum(dim=(0, 1)).double().cpu()
        err = s if err is None else err + s
        cnt += valid.sum().item()
    policy.train()
    per_joint = np.degrees((err / max(cnt, 1)).numpy() * action_std)
    return tot / max(n, 1), float(per_joint.mean()), per_joint


class WithCoord(torch.utils.data.Dataset):
    """The items of `dataset` with what says which block is meant: `coords` [frames, D], the coordinate token's input
    already scaled (or a language embedding per frame), and/or `uv` [frames, 2], where the marker is drawn in the
    overhead picture (pixels of a 640 x 480 picture)."""

    def __init__(self, dataset, coords=None, uv=None):
        self.dataset = dataset; self.coords = None if coords is None else torch.from_numpy(np.asarray(coords, np.float32)); self.uv = uv
        self.root = getattr(dataset, 'root', None)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        item = self.dataset[i]
        if self.coords is not None:
            item[COORD_KEY] = self.coords[i]
        if self.uv is not None:
            k = 'observation.images.' + MARKER['camera']; im = item[k]
            item[k] = draw_marker(im[0] if im.dim() == 4 else im, self.uv[i]).reshape(im.shape)       # lerobot gives [1, 3, H, W], the frame cache [H, W, 3]
        return item


def frame_coords(table, spans, repo_ids, n):
    """[n, 2]: every frame's scaled block place, from the table of block_xy.py and the trainer's episode spans"""
    out = np.zeros((n, 2), np.float32)
    for k, e, a, b in spans:
        xy = table.get(repo_ids[k], {}).get('xy', {}).get(str(e))
        if xy is None:
            sys.exit(f'--coord: no block place for {repo_ids[k]} episode {e} (tools/training/block_xy.py {repo_ids[k]})')
        out[a:b] = normalise_xy(xy)
    return out


def frame_language(table, spans, repo_ids, n):
    """[n, 768]: every frame's instruction as its frozen text embedding, and how many episodes got each instruction"""
    emb = json.loads(LANGUAGE_FILE.read_text()); out = np.zeros((n, emb['dim']), np.float32); count = {}
    for k, e, a, b in spans:
        t = table.get(repo_ids[k], {}); xy = t.get('xy', {}).get(str(e)); other = t.get('second_xy', {}).get(str(e))
        if xy is None:
            sys.exit(f'--language: no block place for {repo_ids[k]} episode {e} (tools/training/block_xy.py {repo_ids[k]})')
        p = prompt_for(xy, [other] if other else []); out[a:b] = emb['prompts'][p]; count[p] = count.get(p, 0) + 1
    return out, count


def frame_uv(table, spans, repo_ids, n):
    """[n, 2]: every frame's marker place, the pixel of the block's start in the overhead picture"""
    out = np.zeros((n, 2), np.float32)
    for k, e, a, b in spans:
        uv = table.get(repo_ids[k], {}).get('uv', {}).get(str(e))
        if uv is None:
            sys.exit(f'--marker: no pixel for {repo_ids[k]} episode {e} (tools/training/block_xy.py {repo_ids[k]})')
        out[a:b] = uv
    return out


def to_device(batch, device):
    batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    for k, v in batch.items():      # frame cache: uint8 [B, H, W, C] -> float [B, C, H, W] on the device
        if isinstance(v, torch.Tensor) and v.dtype == torch.uint8 and v.dim() == 4:
            batch[k] = v.permute(0, 3, 1, 2).float().div_(255.0)
    return batch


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
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_pre_post_processors
    import lerobot

    args = parse_args()
    if args.backbone == 'resnet18':
        from lerobot.policies.act.modeling_act import ACTPolicy as Policy
        make_policy = Policy
    else:
        from act_vit import ACTViTPolicy as Policy
        make_policy = lambda c, **kw: Policy(c, vit_model=args.backbone, **kw)  # noqa: E731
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
    recorded = list(input_features)          # what the datasets hold: the coordinate is added by this trainer
    if args.coord + args.language + args.marker > 1:
        sys.exit('--coord, --language and --marker each say which block is meant: give one')
    if args.marker and MARKER['camera'] not in cameras:
        sys.exit('--marker draws in the %s picture, which --cameras leaves out' % MARKER['camera'])
    if args.coord:
        input_features[COORD_KEY] = PolicyFeature(type=FeatureType.ENV, shape=(2,))
    if args.language:
        input_features[COORD_KEY] = PolicyFeature(type=FeatureType.ENV, shape=(json.loads(LANGUAGE_FILE.read_text())['dim'],))
    print(f'dataset {args.dataset}: {total_episodes} episodes, {total_frames} frames, {meta.fps} fps, robot_type {meta.robot_type}')
    print(f'inputs {list(input_features)}  outputs {list(output_features)}')

    cfg = ACTConfig(input_features=input_features, output_features=output_features,
                    chunk_size=args.chunk_size, n_action_steps=args.chunk_size)
    policy = make_policy(cfg).to(device)
    policy.train()
    if len(metas) > 1:
        from lerobot.datasets.compute_stats import aggregate_stats
        stats = aggregate_stats([dict(m.stats) for m in metas])
    else:
        stats = dict(meta.stats)
    pre, post = make_pre_post_processors(cfg, dataset_stats=copy.deepcopy(stats))

    delta_timestamps = {'action': [i / meta.fps for i in range(args.chunk_size)]}
    delta_timestamps.update({k: [0.0] for k in recorded})
    if args.frame_cache:
        from frame_cache import CachedFrames
        dataset = CachedFrames(repo_ids, args.frame_cache, args.chunk_size, set(cameras))
        print(f'frame cache {args.frame_cache}: {len(dataset)} frames')
    elif len(repo_ids) > 1:
        from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset
        dataset = MultiLeRobotDataset(repo_ids, root=args.root, delta_timestamps=delta_timestamps)
    else:
        dataset = LeRobotDataset(args.dataset, root=args.root, delta_timestamps=delta_timestamps)
    # hold out whole episodes (every Nth of each dataset); normalisation stats still cover all of them
    spans = episode_spans(repo_ids, metas, dataset, args.frame_cache)
    assert spans[-1][3] == len(dataset), (spans[-1], len(dataset))
    dataset_root = str(getattr(dataset, 'root', args.root or ''))
    prompts = None
    if args.coord:
        dataset = WithCoord(dataset, frame_coords(json.loads(Path(args.coord_file).read_text()), spans, repo_ids, len(dataset)))
        print(f'coordinate token: block places from {args.coord_file}, scaled over x {COORD_BOUNDS[0]}, y {COORD_BOUNDS[1]} m')
    if args.language:
        emb, prompts = frame_language(json.loads(Path(args.coord_file).read_text()), spans, repo_ids, len(dataset))
        dataset = WithCoord(dataset, emb)
        print(f'language token: {LANGUAGE_FILE.name}, episodes per instruction {prompts}')
    if args.marker:
        dataset = WithCoord(dataset, uv=frame_uv(json.loads(Path(args.coord_file).read_text()), spans, repo_ids, len(dataset)))
        print(f'marker: {MARKER} at the pixels of {args.coord_file}')
    hold, drop = episode_lists(args.hold, repo_ids), episode_lists(args.drop, repo_ids)
    for what, lists in (('--hold', hold), ('--drop', drop)):
        for k, eps in lists.items():
            missing = eps - {e for kk, e, _, _ in spans if kk == k}
            if missing:
                sys.exit(f'{what}: {repo_ids[k]} has no episodes {sorted(missing)}')
    held = [sp for sp in spans if (args.val_every > 0 and sp[1] % args.val_every == args.val_every - 1) or sp[1] in hold.get(sp[0], ())]
    dropped = [sp for sp in spans if sp[1] in drop.get(sp[0], ()) and sp not in held]
    val_loader, val_episodes, dropped_episodes = None, {}, {}
    train_set = dataset
    keep = np.ones(len(dataset), bool)
    for k, e, a, b in dropped:
        keep[a:b] = False
        dropped_episodes.setdefault(repo_ids[k], []).append(e)
    if dropped:
        print(f'dropped (not trained on, not scored): {dropped_episodes}, {int((~keep).sum())} frames')
    if held:
        held_frames = np.concatenate([np.arange(a, b) for _, _, a, b in held])
        keep[held_frames] = False
    if not keep.all():
        train_set = torch.utils.data.Subset(dataset, np.where(keep)[0].tolist())
    if held:
        pick = held_frames[np.linspace(0, len(held_frames) - 1, min(args.val_samples, len(held_frames))).astype(int)]
        nw = 0 if args.frame_cache else min(2, args.num_workers)
        val_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, pick.tolist()), batch_size=args.batch_size,
                                                 shuffle=False, num_workers=nw, persistent_workers=nw > 0)
        for k, e, _, _ in held:
            val_episodes.setdefault(repo_ids[k], []).append(e)
        print(f'validation: {len(held)} held-out episodes {val_episodes}, {len(held_frames)} frames, {len(pick)} scored each pass; training on {len(train_set)} frames')
    # frames trained on per dataset; with --dataset_weights, draw each dataset at its given share
    of = np.zeros(len(dataset), int)
    for k, _, a, b in spans:
        of[a:b] = k
    of = of[keep]
    train_frames = np.bincount(of, minlength=len(repo_ids))
    shares, sampler = (train_frames / train_frames.sum()), None
    if args.dataset_weights:
        w = np.array([float(x) for x in args.dataset_weights.split(',')])
        if len(w) != len(repo_ids) or (w < 0).any() or (w[train_frames == 0] > 0).any():
            sys.exit(f'--dataset_weights needs {len(repo_ids)} shares, none for a dataset with no training frames')
        shares = w / w.sum()
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(shares[of] / train_frames[of], dtype=torch.double),
                                                         num_samples=len(of), replacement=True)
    print('training frames ' + ', '.join(f"{r.split('/')[-1]} {n} ({100 * sh:.1f} % of the draws)" for r, n, sh in zip(repo_ids, train_frames, shares)))
    loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=True,
                                         num_workers=args.num_workers, pin_memory=device.type != 'cpu',
                                         persistent_workers=args.num_workers > 0)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-7)

    start_step, best_loss = 0, float('inf')
    if args.resume:
        ckpt = find_checkpoint(args.resume)
        policy = (Policy.from_pretrained(str(ckpt), config=cfg) if args.backbone == 'resnet18' else Policy.from_pretrained(str(ckpt), config=cfg, strict=True, vit_model=args.backbone)).to(device)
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
        'dataset_repo_id': args.dataset, 'dataset_root': dataset_root, 'robot_type': meta.robot_type,
        'fps': meta.fps, 'total_episodes': total_episodes, 'total_frames': total_frames,
        'cameras': cameras,
        'camera_resolutions': {c: list(meta.features['observation.images.' + c]['shape']) for c in cameras},
        'units': 'radians, model joint convention (zero = jig pose); lerobot mean/std normalisation inside the policy processors',
        'state_names': state_names, 'action_names': meta.features['action'].get('names'),
        'action_dim': output_features['action'].shape[0], 'chunk_size': args.chunk_size,
        'model_type': 'act_' + args.backbone, 'backbone': args.backbone,
        'coord': {'key': COORD_KEY, 'what': "the block's place (x, y) on the mat at the start of the episode, m, scaled to [-1, 1] over the bounds and clamped",
                  'bounds': {'x': list(COORD_BOUNDS[0]), 'y': list(COORD_BOUNDS[1])}, 'file': Path(args.coord_file).name} if args.coord else None,
        'language': {'key': COORD_KEY, 'what': 'frozen SigLIP text embedding of the instruction (act_io.prompt_for), through one linear layer in the place of the coordinate token',
                     'file': LANGUAGE_FILE.name, 'episodes_per_instruction': prompts} if args.language else None,
        'marker': {**MARKER, 'what': "a disc at the pixel of the block's start in the overhead picture, on every frame"} if args.marker else None,
        'lr': args.lr, 'weight_decay': args.weight_decay, 'batch_size': args.batch_size,
        'steps': args.steps, 'seed': args.seed, 'amp': args.amp, 'val_episodes': val_episodes, 'dropped_episodes': dropped_episodes, 'train_frames': len(train_set),
        'train_frames_per_dataset': dict(zip(repo_ids, train_frames.tolist())), 'draw_share_per_dataset': dict(zip(repo_ids, np.round(shares, 4).tolist())),
        'scene': SCENE, 'urdf': URDF, 'ros_so100_commit': git_commit(), 'lerobot_version': lerobot.__version__,
        'torch_version': torch.__version__, 'command': ' '.join(sys.argv), 'started': datetime.now().isoformat(timespec='seconds'),
    }
    (output_dir / 'training_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'output {output_dir}  params {sum(p.numel() for p in policy.parameters()):,}  device {device}')

    tb = None
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(str(output_dir / 'tb'), purge_step=start_step + 1 if args.resume else None)
            tb.add_text('metadata', '```\n' + json.dumps(metadata, indent=2) + '\n```', start_step)
            print(f'tensorboard: tensorboard --logdir {output_dir.parent}')
        except ImportError:
            print('tensorboard not installed (pip install tensorboard): no event files')
    action_std = np.asarray(stats['action']['std'], np.float64)
    joint_names = [str(n).split('.')[0] for n in (meta.features['action'].get('names') or range(len(action_std)))]

    it = iter(loader)
    running, running_kl, running_gn, n_running, t0 = 0.0, 0.0, 0.0, 0, time.time()
    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        batch = to_device(batch, device)
        batch = pre(batch)
        if batch['observation.state'].dim() == 3:          # delta_timestamps [0.0] gives [B, 1, D]
            batch['observation.state'] = batch['observation.state'].squeeze(1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp and device.type == 'cuda'):
            loss, out = policy.forward(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optimizer.step(); scheduler.step()
        running += loss.item(); running_kl += float(out.get('kld_loss', 0.0)); running_gn += float(gn); n_running += 1

        if step % args.log_freq == 0 or step == args.steps:
            avg = running / n_running
            best_loss = min(best_loss, avg)
            rate = n_running / (time.time() - t0)
            eta = (args.steps - step) / rate / 60 if rate else 0
            print(f'step {step:6d}/{args.steps}  loss {avg:.4f}  kl {running_kl / n_running:.4f}  '
                  f'lr {scheduler.get_last_lr()[0]:.2e}  {rate:.1f} it/s  eta {eta:.0f} min', flush=True)
            if tb:
                kl = running_kl / n_running
                tb.add_scalar('train/loss', avg, step); tb.add_scalar('train/kl', kl, step)
                tb.add_scalar('train/l1', avg - cfg.kl_weight * kl if cfg.use_vae else avg, step)
                tb.add_scalar('train/grad_norm', running_gn / n_running, step)
                tb.add_scalar('train/lr', scheduler.get_last_lr()[0], step)
                tb.add_scalar('perf/steps_per_s', rate, step); tb.add_scalar('perf/samples_per_s', rate * args.batch_size, step)
            running, running_kl, running_gn, n_running, t0 = 0.0, 0.0, 0.0, 0, time.time()
        if val_loader is not None and (step % args.val_freq == 0 or step == args.steps):
            tv = time.time()
            v_l1, v_deg, v_joint = validate(policy, pre, val_loader, device, args.amp, action_std)
            print(f'step {step:6d}  val l1 {v_l1:.4f}  {v_deg:.2f} deg mean  per joint {np.round(v_joint, 2).tolist()}  ({time.time() - tv:.0f} s)', flush=True)
            if tb:
                tb.add_scalar('val/l1', v_l1, step); tb.add_scalar('val/error_deg', v_deg, step)
                for nme, v in zip(joint_names, v_joint):
                    tb.add_scalar(f'val_joint_deg/{nme}', float(v), step)
                tb.flush()
            t0 += time.time() - tv      # keep validation time out of the it/s figure
        if step % args.save_freq == 0 and step < args.steps:
            d = save_checkpoint(f'checkpoint_{step:06d}', output_dir, policy, pre, post, optimizer, scheduler, step, best_loss, metadata)
            print(f'saved {d}', flush=True)

    d = save_checkpoint('final', output_dir, policy, pre, post, optimizer, scheduler, args.steps, best_loss, metadata)
    if tb:
        tb.close()
    print(f'done: best loss {best_loss:.4f}, final checkpoint {d}')


if __name__ == '__main__':
    main()
