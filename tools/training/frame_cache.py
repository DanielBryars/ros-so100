"""Decode a dataset's videos once into raw uint8 arrays, so training reads frames instead of seeking video.

    python tools/training/frame_cache.py build danbhf/so100_real_expert_v0[,more] --cache /path/to/cache [--workers 12]
    python tools/training/train_act.py danbhf/so100_real_expert_v0[,more] --frame_cache /path/to/cache ...

Why: with video datasets the trainer is bound by CPU decoding (random seeks into H.264/AV1), not by
the GPU (E8 in docs/experiments.md). A cached frame is one memory-mapped read. Cost: disk. Two
640x480 cameras are 1.84 MB per frame, so 56k frames are 103 GB; put the cache on a fast disk.

Layout: <cache>/<repo_id>/{<camera>.npy (N, H, W, 3) uint8, data.npz (state, action,
episode_index), meta.json}. `CachedFrames` yields the same items the trainer got from LeRobotDataset
with delta_timestamps, except that images come as uint8 [H, W, C] (converted on the GPU): observation.state [D], action [chunk, D],
action_is_pad [chunk] (the chunk is clamped at the episode's last frame and the rest marked pad).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def lerobot_home():
    return Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot'))


def build(repo_id, cache, workers=8, batch=32):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out = Path(cache) / repo_id
    if (out / 'meta.json').exists():
        print(f'{repo_id}: cache already complete at {out}')
        return
    out.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset(repo_id, root=lerobot_home() / repo_id)
    n = len(ds)
    cams = list(ds.meta.camera_keys)
    first = ds[0]
    maps = {}
    for c in cams:
        _, h, w = first[c].shape
        maps[c] = np.lib.format.open_memmap(out / (c.split('.')[-1] + '.npy'), mode='w+', dtype=np.uint8, shape=(n, h, w, 3))
    state = np.zeros((n, first['observation.state'].shape[-1]), np.float32)
    action = np.zeros((n, first['action'].shape[-1]), np.float32)
    episode = np.zeros(n, np.int64)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    i = 0
    import time
    t0 = time.time()
    for b in loader:
        k = len(b['index'])
        for c in cams:
            maps[c][i:i + k] = (b[c] * 255.0).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        state[i:i + k] = b['observation.state'].numpy()
        action[i:i + k] = b['action'].numpy()
        episode[i:i + k] = b['episode_index'].numpy()
        i += k
        if (i // batch) % 50 == 0:
            print(f'{repo_id}: {i}/{n} frames, {i / (time.time() - t0):.0f} frames/s', flush=True)
    for m in maps.values():
        m.flush()
    np.savez(out / 'data.npz', state=state, action=action, episode_index=episode)
    (out / 'meta.json').write_text(json.dumps({'repo_id': repo_id, 'frames': n, 'cameras': cams, 'task': first['task'], 'fps': ds.fps}))
    print(f'{repo_id}: cached {n} frames in {time.time() - t0:.0f} s at {out}')


class CachedFrames(torch.utils.data.Dataset):
    def __init__(self, repo_ids, cache, chunk_size, cameras=None):
        self.parts = []
        self.chunk = chunk_size
        for r in repo_ids:
            d = Path(cache) / r
            meta = json.loads((d / 'meta.json').read_text())
            z = np.load(d / 'data.npz')
            ep = z['episode_index']
            # last frame index of each frame's episode
            ends = np.zeros(len(ep), np.int64)
            for e in np.unique(ep):
                idx = np.where(ep == e)[0]
                ends[idx] = idx[-1]
            cams = [c for c in meta['cameras'] if cameras is None or c.split('.')[-1] in cameras]
            self.parts.append(dict(dir=d, n=meta['frames'], cams=cams, task=meta['task'], state=z['state'], action=z['action'], ends=ends, episode=ep, maps=None))
        self.offsets = np.cumsum([0] + [p['n'] for p in self.parts])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side='right') - 1)
        p = self.parts[k]
        j = i - int(self.offsets[k])
        if p['maps'] is None:      # opened per worker process: (file, data offset, frame shape) per camera
            p['maps'] = {}
            for c in p['cams']:
                f = p['dir'] / (c.split('.')[-1] + '.npy')
                m = np.load(f, mmap_mode='r')
                p['maps'][c] = (open(f, 'rb', buffering=0), m.offset, m.shape[1:])
                del m
        # uint8 HWC by plain file reads: the trainer moves it to the GPU and converts there (float
        # conversion and 7 MB per sample of inter-process copying in the workers cost more than
        # decoding). Not a memory map: random reads over a map as large as the machine's RAM grow
        # every worker's working set until the system runs short (4 Dec 2026, 63 GB cache, 63 GB RAM).
        item = {}
        for c in p['cams']:
            f, off, shape = p['maps'][c]
            a = np.empty(shape, np.uint8)
            f.seek(off + j * a.nbytes)
            if f.readinto(a) != a.nbytes:
                raise IOError(f'short read of frame {j} from {f.name}')
            item[c] = torch.from_numpy(a)
        end = int(p['ends'][j])
        idx = np.minimum(np.arange(j, j + self.chunk), end)
        item['observation.state'] = torch.from_numpy(p['state'][j])
        item['action'] = torch.from_numpy(p['action'][idx])
        item['action_is_pad'] = torch.from_numpy(np.arange(j, j + self.chunk) > end)
        item['task'] = p['task']
        return item


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build'])
    ap.add_argument('datasets', help='comma-separated repo ids')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    for r in a.datasets.split(','):
        build(r.strip(), a.cache, a.workers)
