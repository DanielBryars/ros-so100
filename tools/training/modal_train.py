"""Train ACT on Modal with the same train_act.py, datasets and outputs on a persistent volume.

One-time:  modal setup                                   (browser login; token lands in ~/.modal.toml)
Upload:    python tools/training/modal_train.py upload danbhf/so100_real_expert_v0 [more repo ids...]
           (reads each from the local LeRobot cache, HF_LEROBOT_HOME or ~/.cache/huggingface/lerobot)
Train:     modal run tools/training/modal_train.py --dataset danbhf/so100_real_expert_v0,danbhf/so100_real_expert_v1 --steps 80000 --gpu A100
           (detached: modal run --detach ...; progress: modal app logs so100-train)
Fetch:     python tools/training/modal_train.py download <run-name> [local outputs dir]
List:      python tools/training/modal_train.py ls
Watch:     python tools/training/modal_train.py sync <run-name> [seconds]   (pulls <run>/tb into outputs/train/<run>/ for a local TensorBoard)
Fast:      add --cache to `modal run`: frames are decoded once to the container's disk first (minutes), then training is GPU-bound

Layout on the volume `so100-train`: /vol/lerobot/<repo_id>/ (datasets, i.e. HF_LEROBOT_HOME) and
/vol/outputs/<run>/ (checkpoints as train_act.py writes them: checkpoint_NNNNNN/, final/,
training_metadata.json). The image pins what the desktop runs: lerobot 0.4.3, draccus 0.10.0,
torch cu128, PyAV decoding. GPU is chosen per run (`SO100_MODAL_GPU=T4|L4|A10G|L40S|A100|H100`
in the environment, default A10G); ACT with two 640x480 cameras at batch 8 is small, the
dataloader (video decode) is the limit, so `--workers` and the function's cpu matter more than the
GPU. Verified 3 Dec 2026: 300 steps on an A10G at 5.2 it/s with 4 workers.
"""
import os
import subprocess
import sys
from pathlib import Path

import modal

APP = 'so100-train'
VOL = 'so100-train'
REMOTE_ROOT = '/vol'
HERE = Path(__file__).resolve().parent

app = modal.App(APP)
volume = modal.Volume.from_name(VOL, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('ffmpeg', 'libgl1', 'libglib2.0-0', 'git')
    .pip_install('torch==2.7.1', 'torchvision==0.22.1', index_url='https://download.pytorch.org/whl/cu128')   # lerobot 0.4.3 pins torch < 2.8; no torchcodec (its cu128 wheel wants NPP libs the image lacks), lerobot decodes with PyAV
    .pip_install('lerobot==0.4.3', 'draccus==0.10.0', 'av', 'opencv-python-headless', 'numpy', 'tensorboard')
    .run_commands('pip uninstall -y torchcodec')   # if the resolver pulls it in, lerobot picks it and it fails on our videos in this image (6 Dec 2026); PyAV works
    .env({'HF_LEROBOT_HOME': f'{REMOTE_ROOT}/lerobot', 'PYTHONUNBUFFERED': '1'})
    .add_local_dir(str(HERE), remote_path='/root/training')
)

GPU = os.environ.get('SO100_MODAL_GPU', 'A10G')
CPU = float(os.environ.get('SO100_MODAL_CPU', '8'))      # dataloader cores: decoding is the bottleneck
MEM = int(os.environ.get('SO100_MODAL_MEM', '16384'))  # MiB


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEM, volumes={REMOTE_ROOT: volume}, timeout=12 * 3600)   # video decode is the limit: give the workers cores
def train(dataset: str, steps: int, batch_size: int, lr: float, chunk_size: int, workers: int, run: str, resume: str, extra: str, cache: bool = False):
    import shlex
    import time
    cache_dir = '/tmp/frame_cache'
    if cache:      # decode every frame once to the container's local disk, then train from raw frames (GPU-bound instead of decode-bound)
        t0 = time.time()
        rc = subprocess.call([sys.executable, '/root/training/frame_cache.py', 'build', dataset, '--cache', cache_dir, '--workers', str(workers)], cwd='/root/training')
        print(f'frame cache built in {time.time() - t0:.0f} s, exit {rc}', flush=True)
        if rc:
            return rc
    out = Path(REMOTE_ROOT) / 'outputs' / run
    cmd = [sys.executable, '/root/training/train_act.py', dataset, '--steps', str(steps), '--batch_size', str(batch_size),
           '--lr', str(lr), '--chunk_size', str(chunk_size), '--num_workers', str(workers), '--output_dir', str(out),
           '--log_freq', '500', '--save_freq', '10000']
    if resume:
        cmd += ['--resume', str(Path(REMOTE_ROOT) / 'outputs' / resume)]
    if cache:
        cmd += ['--frame_cache', cache_dir]
    cmd += shlex.split(extra)
    print('running:', ' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd='/root/training')
    while proc.poll() is None:      # commit as we go so TensorBoard files and checkpoints are visible from outside
        time.sleep(60)
        volume.commit()
    rc = proc.returncode
    volume.commit()
    print('exit code', rc, 'outputs in', out, flush=True)
    return rc


@app.local_entrypoint()
def main(dataset: str, steps: int = 80000, batch_size: int = 8, lr: float = 1e-5, chunk_size: int = 100,
         workers: int = 8, run: str = '', resume: str = '', extra: str = '', cache: bool = False):
    """modal run tools/training/modal_train.py --dataset <repo[,repo...]> [--steps N] [--run name] [--resume run]"""
    from datetime import datetime
    run = run or f"{dataset.split(',')[0].split('/')[-1]}{'_plus%d' % (dataset.count(',')) if ',' in dataset else ''}_{datetime.now():%Y%m%d_%H%M%S}"
    print(f'run {run} on {GPU}: {dataset}, {steps} steps')
    rc = train.remote(dataset, steps, batch_size, lr, chunk_size, workers, run, resume, extra, cache)
    print(f'done, exit {rc}. Fetch with: python tools/training/modal_train.py download {run}')


# ---- volume helpers (plain CLI, no app run) -------------------------------------------------------
def _local_home():
    return Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot'))


def _cli(argv):
    cmd = argv[0]
    if cmd == 'upload':
        subprocess.call(['modal', 'volume', 'create', VOL])   # the volume exists only once something created it; harmless if it does
        for repo in argv[1:]:
            src = _local_home() / repo
            if not src.is_dir():
                sys.exit(f'{src} not found')
            print(f'uploading {src} -> {VOL}:/lerobot/{repo}')
            subprocess.check_call(['modal', 'volume', 'put', '--force', VOL, str(src), f'/lerobot/{repo}'])
    elif cmd == 'download':
        run = argv[1]
        dest = Path(argv[2]) if len(argv) > 2 else HERE.parents[1] / 'outputs' / 'train'
        dest.mkdir(parents=True, exist_ok=True)
        print(f'downloading {VOL}:/outputs/{run} -> {dest / run}')
        subprocess.check_call(['modal', 'volume', 'get', '--force', VOL, f'/outputs/{run}', str(dest)])
    elif cmd == 'sync':      # keep pulling a run's TensorBoard files so a local TensorBoard shows it live
        import time
        run = argv[1]
        dest = HERE.parents[1] / 'outputs' / 'train' / run
        dest.mkdir(parents=True, exist_ok=True)
        while True:
            subprocess.call(['modal', 'volume', 'get', '--force', VOL, f'/outputs/{run}/tb', str(dest)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(float(argv[2]) if len(argv) > 2 else 60)
    elif cmd == 'ls':
        for sub in ('lerobot/danbhf', 'outputs'):
            print(f'== {sub}')
            subprocess.call(['modal', 'volume', 'ls', VOL, sub])
    else:
        sys.exit(__doc__)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('upload', 'download', 'ls', 'sync'):
    _cli(sys.argv[1:])
