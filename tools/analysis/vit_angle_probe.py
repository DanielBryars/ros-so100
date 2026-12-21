"""Can the backbone see the block's turn? Two offline tests, no arm (docs/experiments.md E38).

render: sim pictures of the bench look (sim_look 'bench') with the arm at its rest pose and one block at a random place
        in the reset area and a random heading; overhead pictures, labels and the block's pixel in a .npz.
probe:  a linear read-out (ridge regression, closed form) of the block's heading from a backbone's features at the
        block: the 3 x 3 patches (ViT at 224) or cells (ResNet-18 layer 4, stride 32) about its centre; at 448 the ViT
        window covers the same mat (6 x 6 patches). Target (cos 2h, sin 2h): a 2 x 4 block looks the same turned 180 deg.
        Train on the first part of the pictures, ridge strength chosen on a held-out part, scored on the rest.
        Median error 45 deg is chance. The block's place (x, y) is read the same way as a check.
sweep:  the policy's first plan (one look, the whole chunk) with the block at fixed places turned in 15 deg steps;
        where the planned jaw tip is lowest, how far the jaws are off square to the block (closing_points.measure).
        A policy that reads the turn keeps that near 0 at every heading; one that does not keeps its jaw heading
        and its error runs with the block's turn.

  PYTHONUTF8=1 .venv-train/Scripts/python.exe tools/analysis/vit_angle_probe.py render --n 2500
  ... probe     (all backbones in BACKBONES; ImageNet weights are fetched into TORCH_HOME, set it off C:)
  ... sweep <run> [<run> ...]
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tools'), str(REPO / 'tools' / 'training'), str(REPO / 'tools' / 'analysis'), str(REPO / 'ros2_ws/src/so100_expert')]
OUT = REPO / 'outputs' / 'vit_probe'
AREA = (0.17, 0.30, -0.05, 0.20)
REST = [0.0, -1.6, 1.58, 1.2, 1.6, -0.17]
DEV = 'cuda'
RUNS = {'T10': 'real_sim_twin_turned_v0_b8_T10_s3', 'T14': 'real_sim_twin_turned_v0_b8_T14_vit_coord_s1', 'T15': 'real_sim_twin_turned_v0_b8_T15_vit_s1',
        'T16': 'real_sim_twin_turned_v0_b8_T16_resnet_coord_s1', 'T18': 'real_sim_twin_turned_two_v0_b8_T18_vit_coord_s1', 'T19': 'real_sim_twin_turned_two_v0_b8_T19_resnet_coord_s2'}


def ckpt(name):
    return REPO / 'outputs' / 'train' / RUNS.get(name, name) / 'final'


# ---------------------------------------------------------------- render
def render(a):
    from sim_replay import Sim
    from sim_look import Look
    from so100_expert.perception import Camera
    cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
    sim = Sim(); look = Look('bench'); look.apply_model(sim.model); rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    ims = np.lib.format.open_memmap(OUT / 'probe_images.npy', mode='w+', dtype=np.uint8, shape=(a.n, 480, 640, 3))
    wr = np.lib.format.open_memmap(OUT / 'probe_wrist.npy', mode='w+', dtype=np.uint8, shape=(a.n, 480, 640, 3))      # for the whole policy (stages)
    lab = np.zeros((a.n, 5), np.float32); t0 = time.time(); n = 0
    while n < a.n:
        x, y, h = rng.uniform(AREA[0], AREA[1]), rng.uniform(AREA[2], AREA[3]), rng.uniform(-math.pi, math.pi)
        sim.reset(np.array(REST), [x, y], h)
        if sim.block_obstructed():
            continue
        ims[n] = look.render(sim, 'overhead_cam'); wr[n] = look.render(sim, 'wrist_cam'); u, v = cam.project(np.array([x, y, 0.0096])); lab[n] = (x, y, h, u, v); n += 1
        if n % 250 == 0:
            print('%d pictures, %.0f ms each' % (n, 1000 * (time.time() - t0) / n), flush=True)
    ims.flush(); wr.flush(); np.save(OUT / 'probe_labels.npy', lab)
    cv2.imwrite(str(OUT / 'probe_examples.png'), np.vstack([np.hstack([ims[i][:, :, ::-1] for i in range(r, r + 3)]) for r in (0, 3)]))


# ---------------------------------------------------------------- features
def vit_at(backbone, size):
    """A copy of a ViTBackbone taking size x size pictures: the 14 x 14 learnt positions resampled (bicubic)."""
    b = copy.deepcopy(backbone)
    if size == 224:
        return b
    pos = b.vit.encoder.pos_embedding.data; g = int(math.sqrt(pos.shape[1] - 1)); n = size // 16
    grid = F.interpolate(pos[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2), size=(n, n), mode='bicubic', align_corners=False)
    b.vit.encoder.pos_embedding = torch.nn.Parameter(torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, n * n, -1)], 1))
    b.vit.image_size = size; b.image_size = size; b.num_patches = n * n
    return b


def window(u, v, size):
    """(row slice, col slice) of the patch grid: the 3 x 3 patches about the block at 224, the same mat at other sizes"""
    k = size // 224; r = int(v * 224 / 480) // 16; c = int(u * 224 / 640) // 16
    r = min(max(r, 1), 12); c = min(max(c, 1), 12)
    return slice(k * (r - 1), k * (r + 2)), slice(k * (c - 1), k * (c + 2))


def cell_window(u, v):
    r = min(max(int(v) // 32, 1), 13); c = min(max(int(u) // 32, 1), 18)
    return slice(r - 1, r + 2), slice(c - 1, c + 2)


def backbones():
    """name -> (function: uint8 batch (B, 480, 640, 3) -> list of feature vectors, one per picture, at the block)"""
    from act_io import load_act
    out = {}

    def from_policy(run):
        policy, pre, _ = load_act(ckpt(run), DEV)
        key = 'observation.images.overhead_cam'

        def norm(x):          # the policy's own picture normalisation (its preprocessor), nothing else of it
            obs = {key: x, 'observation.state': torch.zeros(x.shape[0], 6, device=x.device), 'task': [''] * x.shape[0]}
            return pre(obs)[key]
        return policy, norm

    p, norm = from_policy('T10'); rb = p.model.backbone

    def resnet(x, uv):
        f = rb(norm(x))['feature_map']           # (B, 512, 15, 20)
        return [f[i, :, rs, cs].reshape(-1) for i, (rs, cs) in enumerate(cell_window(u, v) for u, v in uv)]
    out['ResNet-18, plain ACT (T10)'] = resnet
    p14, norm14 = from_policy('T14')
    for size in (224, 448):
        vb = vit_at(p14.model.backbone, size)

        def vit(x, uv, vb=vb, size=size, norm=norm14):
            t = vb(norm(x)); n = size // 16; t = t.reshape(t.shape[0], n, n, -1)
            return [t[i, rs, cs].reshape(-1) for i, (rs, cs) in enumerate(window(u, v, size) for u, v in uv)]
        out['ViT-B/16, vACT+ (T14), %d' % size] = vit
    try:
        import torchvision
        from act_vit import ViTBackbone
        im = ViTBackbone('vit_b_16', pretrained=True).to(DEV).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
        for size in (224, 448):
            vb = vit_at(im, size)

            def vitn(x, uv, vb=vb, size=size):
                t = vb((x - mean) / std); n = size // 16; t = t.reshape(t.shape[0], n, n, -1)
                return [t[i, rs, cs].reshape(-1) for i, (rs, cs) in enumerate(window(u, v, size) for u, v in uv)]
            out['ViT-B/16, ImageNet only, %d' % size] = vitn
    except Exception as e:      # no download: the trained backbones alone
        print('ImageNet ViT left out:', repr(e)[:200])
    return out


def ridge_fit(X, Y, Xv, Yv, alphas=10.0 ** np.arange(-3, 6)):
    """closed-form ridge in the dual (n << d), features standardised on the training part; alpha by held-out error"""
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = (X - mu) / sd; Xvs = (Xv - mu) / sd; ym = Y.mean(0)
    K = Xs @ Xs.T; best = None
    for al in alphas:
        A = torch.linalg.solve(K + al * Xs.shape[1] / 1000 * torch.eye(K.shape[0], device=K.device, dtype=K.dtype), Y - ym)
        err = ((Xvs @ (Xs.T @ A) + ym - Yv) ** 2).mean().item()
        if best is None or err < best[0]:
            best = (err, al, A)
    W = Xs.T @ best[2]
    return lambda Z: ((Z - mu) / sd) @ W + ym, best[1]


def ang_err(pred, h):
    """deg, 0..90: predicted (cos 2h, sin 2h) against the heading h"""
    ph = 0.5 * torch.atan2(pred[:, 1], pred[:, 0])
    d = torch.remainder(ph - h + math.pi / 2, math.pi) - math.pi / 2
    return d.abs() * 180 / math.pi


def probe(a):
    ims = np.load(OUT / 'probe_images.npy', mmap_mode='r'); lab = np.load(OUT / 'probe_labels.npy'); n = len(lab)
    ntr, nva = int(0.6 * n), int(0.2 * n)
    h = torch.tensor(lab[:, 2], dtype=torch.float64, device=DEV)
    Ya = torch.stack([torch.cos(2 * h), torch.sin(2 * h)], 1); Yp = torch.tensor(lab[:, :2], dtype=torch.float64, device=DEV)
    rows = []
    for name, fn in backbones().items():
        t0 = time.time(); feats = []
        with torch.no_grad():
            for s in range(0, n, a.batch):
                x = torch.from_numpy(np.ascontiguousarray(ims[s:s + a.batch])).to(DEV).permute(0, 3, 1, 2).float().div(255)
                feats += [f.double() for f in fn(x, lab[s:s + a.batch, 3:5])]
        X = torch.stack(feats); tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, n)
        fa, al = ridge_fit(X[tr], Ya[tr], X[va], Ya[va]); e = ang_err(fa(X[te]), h[te]).cpu().numpy()
        fp, _ = ridge_fit(X[tr], Yp[tr], X[va], Yp[va]); pe = 1000 * (fp(X[te]) - Yp[te]).norm(dim=1).cpu().numpy()
        etr = ang_err(fa(X[tr]), h[tr]).cpu().numpy()
        rows.append((name, X.shape[1], np.median(e), np.percentile(e, 90), (e < 15).mean() * 100, np.median(etr), np.median(pe), al))
        print('%-34s %6d dims  heading: median %5.1f deg, 90th %5.1f, within 15 deg %4.0f %% (training part %4.1f)  place: median %4.1f mm  (alpha %g, %.0f s)'
              % (*rows[-1], time.time() - t0), flush=True)
        np.save(OUT / ('probe_err_%s.npy' % name.split(',')[0].replace('/', '').replace(' ', '') + name.split(',')[-1].strip().replace(' ', '_').replace('(', '').replace(')', '')), e)
        del X, feats; torch.cuda.empty_cache()
    with open(OUT / 'probe_results.csv', 'w') as f:
        f.write('backbone,dims,median_deg,p90_deg,within15_pct,train_median_deg,place_median_mm,alpha\n')
        for r in rows:
            f.write('"%s",%d,%.2f,%.2f,%.1f,%.2f,%.2f,%g\n' % r)


# ---------------------------------------------------------------- stages
def stages(a):
    """The same read-out at each stage of the whole policy (both pictures, the rest pose, the coordinate if it takes one):
    backbone and projection at the block (3 x 3), the transformer encoder's output at the block's overhead tokens, the
    mean of its overhead tokens, the decoder's output at 5 points of the chunk, and the plan (100 x 6 actions, normalised)."""
    from act_io import COORD_KEY, coord_obs, load_act, load_metadata
    ims = np.load(OUT / 'probe_images.npy', mmap_mode='r'); wr = np.load(OUT / 'probe_wrist.npy', mmap_mode='r'); lab = np.load(OUT / 'probe_labels.npy'); n = len(lab)
    ntr, nva = int(0.6 * n), int(0.2 * n); tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, n)
    h = torch.tensor(lab[:, 2], dtype=torch.float64, device=DEV); Ya = torch.stack([torch.cos(2 * h), torch.sin(2 * h)], 1)
    table = {}
    for run in a.runs:
        policy, pre, _ = load_act(ckpt(run), DEV); meta = load_metadata(ckpt(run)); m = policy.model; vit = meta.get('backbone', 'resnet18') != 'resnet18'
        n1 = 2 + (1 if policy.config.env_state_feature else 0); grid = (14, 14) if vit else (15, 20)
        cap = {}

        def hook(name):
            def f(mod, inp, out):
                cap.setdefault(name, []).append(out['feature_map'] if isinstance(out, dict) else out)
            return f
        hs = [m.backbone.register_forward_hook(hook('backbone')), m.encoder_img_feat_input_proj.register_forward_hook(hook('projection')),
              m.encoder.register_forward_hook(hook('encoder')), m.decoder.register_forward_hook(hook('decoder')), m.action_head.register_forward_hook(hook('plan'))]
        feats = {}
        with torch.no_grad():
            for s in range(0, n, a.batch):
                e = min(n, s + a.batch); B = e - s; cap.clear()
                obs = {'observation.state': torch.tensor(REST, dtype=torch.float32).repeat(B, 1), 'task': [''] * B}
                for key, arr in (('overhead_cam', ims), ('wrist_cam', wr)):
                    obs['observation.images.' + key] = torch.from_numpy(np.ascontiguousarray(arr[s:e])).permute(0, 3, 1, 2).float().div(255)
                if policy.config.env_state_feature:
                    obs[COORD_KEY] = torch.cat([coord_obs(meta, float(x), float(y)) for x, y in lab[s:e, :2]])
                policy.predict_action_chunk(pre(obs))
                bb, pj = cap['backbone'][0], cap['projection'][0]          # the first call is the overhead camera
                if vit:
                    bb = bb.reshape(B, 14, 14, -1); pj = pj.reshape(B, 14, 14, -1)
                else:
                    bb = bb.permute(0, 2, 3, 1); pj = pj.permute(0, 2, 3, 1)
                enc = cap['encoder'][0].permute(1, 0, 2); ov = enc[:, n1:n1 + grid[0] * grid[1]].reshape(B, grid[0], grid[1], -1)
                dec = cap['decoder'][0]; dec = dec.permute(1, 0, 2) if dec.shape[1] == B and dec.shape[0] != B else dec
                plan = cap['plan'][0]
                for i in range(B):
                    u, v = lab[s + i, 3:5]; rs, cs = window(u, v, 224) if vit else cell_window(u, v)
                    for name, t in (('backbone at the block', bb[i, rs, cs]), ('projection at the block', pj[i, rs, cs]), ('encoder out at the block', ov[i, rs, cs]),
                                    ('encoder out, overhead mean', ov[i].mean((0, 1))), ('decoder out, 5 steps', dec[i, [0, 25, 50, 75, 99]]), ('plan, 100 x 6', plan[i])):
                        feats.setdefault(name, []).append(t.reshape(-1).double())
        for hh in hs:
            hh.remove()
        for name, f in feats.items():
            X = torch.stack(f); fa, al = ridge_fit(X[tr], Ya[tr], X[va], Ya[va]); err = ang_err(fa(X[te]), h[te]).cpu().numpy()
            table.setdefault(name, {})[run] = (np.median(err), (err < 15).mean() * 100, X.shape[1])
            print('%-5s %-28s %6d dims  heading median %5.1f deg, within 15 deg %4.0f %%' % (run, name, X.shape[1], np.median(err), (err < 15).mean() * 100), flush=True)
        del policy, feats; torch.cuda.empty_cache()
    with open(OUT / 'stages.csv', 'w') as f:
        f.write('stage,' + ','.join('%s_median_deg,%s_within15_pct' % (r, r) for r in a.runs) + '\n')
        for name, d in table.items():
            f.write('"%s",' % name + ','.join('%.2f,%.1f' % d[r][:2] for r in a.runs) + '\n')


# ---------------------------------------------------------------- maps
def maps(a):
    """Where in the picture the turn can be read, and where the decoder looks. For each offset from the block's cell, a
    read-out from that one token (backbone output, transformer encoder output); the decoder's attention over the
    overhead tokens (its one layer, heads averaged), by offset from the block and as shares of the whole. One test
    picture's guesses at every token are kept for the explainer figure. Writes outputs/vit_probe/maps_<run>.npz."""
    from act_io import COORD_KEY, coord_obs, load_act, load_metadata
    ims = np.load(OUT / 'probe_images.npy', mmap_mode='r'); wr = np.load(OUT / 'probe_wrist.npy', mmap_mode='r'); lab = np.load(OUT / 'probe_labels.npy'); n = len(lab)
    ntr, nva = int(0.6 * n), int(0.2 * n); idx = np.arange(n)
    h = torch.tensor(lab[:, 2], dtype=torch.float64, device=DEV); Ya = torch.stack([torch.cos(2 * h), torch.sin(2 * h)], 1)
    for run in a.runs:
        policy, pre, _ = load_act(ckpt(run), DEV); meta = load_metadata(ckpt(run)); m = policy.model; vit = meta.get('backbone', 'resnet18') != 'resnet18'
        n1 = 2 + (1 if policy.config.env_state_feature else 0); G = (14, 14) if vit else (15, 20); ng = G[0] * G[1]
        if vit:
            cell = np.stack([(lab[:, 4] * 224 / 480 // 16), (lab[:, 3] * 224 / 640 // 16)], 1).astype(int); R = 6
        else:
            cell = np.stack([lab[:, 4] // 32, lab[:, 3] // 32], 1).astype(int); R = 8
        cap = {}

        def hook(name):
            def f(mod, inp, out):
                cap.setdefault(name, []).append(out['feature_map'] if isinstance(out, dict) else out)
            return f
        mha = m.decoder.layers[-1].multihead_attn; fwd = mha.forward
        mha.forward = lambda *x, **k: fwd(*x, **k, need_weights=True, average_attn_weights=False)      # each head's weights
        hs = [m.backbone.register_forward_hook(hook('backbone')), m.encoder.register_forward_hook(hook('encoder')),
              mha.register_forward_hook(hook('attn'))]
        bbs, encs, att = [], [], []
        with torch.no_grad():
            for s in range(0, n, a.batch):
                e = min(n, s + a.batch); B = e - s; cap.clear()
                obs = {'observation.state': torch.tensor(REST, dtype=torch.float32).repeat(B, 1), 'task': [''] * B}
                for key, arr in (('overhead_cam', ims), ('wrist_cam', wr)):
                    obs['observation.images.' + key] = torch.from_numpy(np.ascontiguousarray(arr[s:e])).permute(0, 3, 1, 2).float().div(255)
                if policy.config.env_state_feature:
                    obs[COORD_KEY] = torch.cat([coord_obs(meta, float(x), float(y)) for x, y in lab[s:e, :2]])
                policy.predict_action_chunk(pre(obs))
                bb = cap['backbone'][0]
                bb = bb.reshape(B, 14, 14, -1) if vit else bb.permute(0, 2, 3, 1)
                enc = cap['encoder'][0].permute(1, 0, 2)
                bbs.append(bb.half().cpu()); encs.append(enc[:, n1:n1 + ng].reshape(B, G[0], G[1], -1).half().cpu())
                w = cap['attn'][0][1]            # (B, 8 heads, 100 queries, tokens)
                att.append(w.float().mean(2).cpu())          # mean over the queries: (B, heads, tokens)
        for hh in hs:
            hh.remove()
        del mha.forward
        feats = {'backbone': torch.cat(bbs), 'encoder': torch.cat(encs)}; atth = torch.cat(att).numpy(); att = atth.mean(1); del bbs, encs
        out = {'grid': np.array(G), 'R': R, 'cell': cell, 'n1': n1}
        # attention: shares, and the overhead map by offset from the block (mean over queries, over the test pictures)
        ov = att[:, n1:n1 + ng].reshape(n, G[0], G[1]); out['attn_shares'] = np.stack([att[:, :n1].sum(1), att[:, n1:n1 + ng].sum(1), att[:, n1 + ng:].sum(1)], 1)
        win = np.array([ov[i, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].sum() for i, (r, c) in enumerate(cell)]); out['attn_block3x3'] = win
        ovh = atth[:, :, n1:n1 + ng].reshape(n, -1, G[0], G[1])         # each head: its share on the overhead, on the block's 3 x 3, on each 1-d token
        out['head_overhead'] = ovh.sum((2, 3)); out['head_block3x3'] = np.array([ovh[i, :, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].sum((1, 2)) for i, (r, c) in enumerate(cell)])
        out['head_1d'] = atth[:, :, :n1]; out['example_attn_heads'] = ovh[a.example]
        te0 = ntr + nva
        for k in range(ovh.shape[1]):
            o = out['head_overhead'][te0:, k].mean(); bl = out['head_block3x3'][te0:, k].mean()
            print('%-5s head %d: overhead %.2f, wrist %.2f, 1-d tokens %s; on the block 3 x 3 %.3f (uniform over its overhead share %.3f)'
                  % (run, k, o, atth[te0:, k, n1 + ng:].sum(1).mean(), ' '.join('%.3f' % z for z in out['head_1d'][te0:, k].mean(0)), bl, o * 9 / ng), flush=True)
        amap = np.zeros((2 * R + 1, 2 * R + 1)); cnt = np.zeros_like(amap)
        for i in range(ntr + nva, n):
            r, c = cell[i]
            for dr in range(-R, R + 1):
                for dc in range(-R, R + 1):
                    if 0 <= r + dr < G[0] and 0 <= c + dc < G[1]:
                        amap[dr + R, dc + R] += ov[i, r + dr, c + dc]; cnt[dr + R, dc + R] += 1
        out['attn_by_offset'] = amap / np.maximum(cnt, 1)
        ex = a.example; out['example'] = ex; out['example_attn'] = ov[ex]
        print('%-5s decoder attention: 1-d tokens %.2f, overhead %.2f, wrist %.2f; on the 3 x 3 at the block %.3f (uniform over the overhead would give %.3f)'
              % (run, *out['attn_shares'][ntr + nva:].mean(0), win[ntr + nva:].mean(), out['attn_shares'][ntr + nva:, 1].mean() * 9 / ng), flush=True)
        # the read-out from one token at each offset from the block
        for st, X0 in feats.items():
            med = np.full((2 * R + 1, 2 * R + 1), np.nan); guess = np.full((2 * R + 1, 2 * R + 1), np.nan)
            for dr in range(-R, R + 1):
                for dc in range(-R, R + 1):
                    rr, cc = cell[:, 0] + dr, cell[:, 1] + dc; ok = (rr >= 0) & (rr < G[0]) & (cc >= 0) & (cc < G[1])
                    tr = idx[ok & (idx < ntr)]; va = idx[ok & (idx >= ntr) & (idx < ntr + nva)]; te = idx[ok & (idx >= ntr + nva)]
                    if len(tr) < 300 or len(te) < 100:
                        continue
                    X = X0[torch.from_numpy(np.where(ok)[0]), torch.from_numpy(rr[ok]), torch.from_numpy(cc[ok])].to(DEV).double()
                    pos = np.full(n, -1); pos[np.where(ok)[0]] = np.arange(ok.sum()); T = lambda j: torch.from_numpy(pos[j]).to(DEV)
                    fa, _ = ridge_fit(X[T(tr)], Ya[tr], X[T(va)], Ya[va]); med[dr + R, dc + R] = np.median(ang_err(fa(X[T(te)]), h[te]).cpu().numpy())
                    if ok[ex]:
                        p = fa(X[T(np.array([ex]))]); guess[dr + R, dc + R] = (0.5 * torch.atan2(p[0, 1], p[0, 0])).item()
            out['err_' + st] = med; out['guess_' + st] = guess
            print('%-5s %-8s one token: at the block %.1f deg; best %.1f; offsets within 15 deg: %d of %d' % (run, st, med[R, R], np.nanmin(med), (med < 15).sum(), np.isfinite(med).sum()), flush=True)
        np.savez(OUT / ('maps_%s.npz' % run), **out)
        del policy, feats, att; torch.cuda.empty_cache()


# ---------------------------------------------------------------- sweep
PLACES = [(0.20, 0.00), (0.25, 0.05), (0.28, 0.12), (0.22, 0.15), (0.27, -0.02), (0.20, 0.09)]


def sweep(a):
    from sim_replay import Sim
    from sim_look import Look
    from act_io import COORD_KEY, coord_obs, load_act, load_metadata
    import closing_points as C
    sim = Sim(); look = Look('bench'); look.apply_model(sim.model); scenes = []
    for x, y in PLACES:
        for d in range(0, 180, a.step):
            sim.reset(np.array(REST), [x, y], math.radians(d))
            if not sim.block_obstructed():
                scenes.append((x, y, d, {c: look.render(sim, c) for c in ('overhead_cam', 'wrist_cam')}))
    print('%d scenes' % len(scenes), flush=True); OUT.mkdir(parents=True, exist_ok=True); rows = []
    for run in a.runs:
        policy, pre, post = load_act(ckpt(run), DEV, {'n_action_steps': 100}); meta = load_metadata(ckpt(run))
        cams = [c for c in ('overhead_cam', 'wrist_cam') if c in (meta.get('cameras') or ('overhead_cam', 'wrist_cam'))]
        for x, y, d, im in scenes:
            obs = {'observation.state': torch.tensor(REST, dtype=torch.float32).unsqueeze(0), 'task': ['']}
            for c in cams:
                obs['observation.images.' + c] = torch.from_numpy(im[c]).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            co = coord_obs(meta, x, y)
            if co is not None:
                obs[COORD_KEY] = co
            policy.reset(); q = []
            with torch.no_grad():
                for _ in range(100):
                    q.append(post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy().astype(np.float64))
            q = np.array(q); g = q[:, 5]; k = int(np.argmax(g)); j = None
            for i in range(k, len(g)):          # the planned closing: the gripper command 0.4 rad down from its widest
                if g[i] < g[k] - 0.4:
                    j = i; break
            if j is None:
                rows.append((run, x, y, d, -1, '', '', '', '', '')); continue
            C.kin.set(q[j]); z = C.kin.point()[2]; m = C.measure(q[j], np.array([x, y]), math.radians(d))
            rows.append((run, x, y, d, j, round(1000 * z, 1), m['jaw_heading_deg'], m['turn_deg'], m['side_mm'], round(1000 * math.hypot(m['tip_x'] - x, m['tip_y'] - y), 1)))
        r = [w for w in rows if w[0] == run]; c = [w for w in r if w[4] >= 0]
        print('%-6s a closing in the first plan in %d of %d; there off square median %.0f deg; tip from the block median %.0f mm; tick median %.0f'
              % (run, len(c), len(r), np.median([abs(w[7]) for w in c]) if c else float('nan'), np.median([w[9] for w in c]) if c else float('nan'), np.median([w[4] for w in c]) if c else float('nan')), flush=True)
        del policy; torch.cuda.empty_cache()
    with open(OUT / ('sweep_%s.csv' % a.tag), 'w') as f:
        f.write('run,x,y,heading_deg,tick,tip_z_mm,jaw_heading_deg,turn_deg,side_mm,tip_to_block_mm\n')
        for w in rows:
            f.write(','.join(str(v) for v in w) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('render'); r.add_argument('--n', type=int, default=2500); r.add_argument('--seed', type=int, default=0)
    p = sp.add_parser('probe'); p.add_argument('--batch', type=int, default=16)
    g = sp.add_parser('stages'); g.add_argument('runs', nargs='+'); g.add_argument('--batch', type=int, default=16)
    s = sp.add_parser('sweep'); s.add_argument('runs', nargs='+'); s.add_argument('--step', type=int, default=15); s.add_argument('--tag', default='main')
    mp = sp.add_parser('maps'); mp.add_argument('runs', nargs='+'); mp.add_argument('--batch', type=int, default=16); mp.add_argument('--example', type=int, default=2000)
    a = ap.parse_args()
    {'render': render, 'probe': probe, 'stages': stages, 'sweep': sweep, 'maps': maps}[a.cmd](a)


if __name__ == '__main__':
    main()
