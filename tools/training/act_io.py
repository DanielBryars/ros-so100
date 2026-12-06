"""Load an ACT checkpoint written by train_act.py: policy plus its pre/post processors.

    from act_io import load_act
    policy, pre, post = load_act('outputs/train/<run>/final', device='cuda')
    action = post(policy.select_action(pre(obs)))        # obs: batched observation.* tensors + 'task'

Why not just `ACTPolicy.from_pretrained(path)`: lerobot 0.4.3 reads config.json through
`draccus.parse`, which builds an argparse parser for every config field; Python 3.14's argparse
rejects the `str | None` annotations draccus hands it ("TypeError: str | None is not callable"),
with draccus 0.10.0 (lerobot's pin) and 0.11.6 alike. Decoding the JSON with `draccus.decode`
skips the parser and gives the same ACTConfig, which `from_pretrained(path, config=...)` accepts.
"""
import json
from pathlib import Path

import draccus
import torch


def load_act_config(checkpoint_dir):
    from lerobot.policies.act.configuration_act import ACTConfig
    d = json.loads((Path(checkpoint_dir) / 'config.json').read_text())
    kind = d.pop('type', 'act')
    if kind != 'act':
        raise ValueError(f'{checkpoint_dir} holds a {kind!r} policy, not act')
    # a checkpoint written by a different lerobot build can carry fields this one lacks (Modal's
    # PyPI 0.4.3 writes `use_peft`, the desktop's git checkout does not know it): drop those
    import dataclasses
    known = {f.name for f in dataclasses.fields(ACTConfig)}
    dropped = {k: d.pop(k) for k in list(d) if k not in known}
    if dropped:
        print(f'act_io: ignoring config fields this lerobot does not have: {dropped}')
    with draccus.config_type('json'):
        return draccus.decode(ACTConfig, d)


def load_act(checkpoint_dir, device='cuda', overrides=None):
    """(policy in eval mode on `device`, preprocessor, postprocessor) from a train_act.py checkpoint.
    `overrides`: config fields to change for deployment, e.g. {'n_action_steps': 25} to replan
    every 25 ticks instead of once per chunk."""
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    checkpoint_dir = str(checkpoint_dir)
    cfg = load_act_config(checkpoint_dir)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    policy = ACTPolicy.from_pretrained(checkpoint_dir, config=cfg).to(torch.device(device)).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=checkpoint_dir,
                                         preprocessor_overrides={'device_processor': {'device': str(device)}})
    return policy, pre, post


def load_metadata(checkpoint_dir):
    return json.loads((Path(checkpoint_dir) / 'training_metadata.json').read_text())
