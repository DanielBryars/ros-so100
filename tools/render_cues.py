"""Render the hands-free recorder's spoken cues (episode counts) once, with a Piper voice.

    <python with piper-tts> tools/render_cues.py <voice.onnx> [out_dir] [max_count] [target]

Writes <out_dir>/<n>.wav for n = 1..max_count (default ~/.cache/so100_cues, 300), the fixed phrases,
and with a target "<n> of <target>.wav" for the auto_episode_node `target` parameter. Existing files are kept.
auto_episode_node plays <cue_dir>/<n>.wav after the saved chime and falls back to spd-say if the
file is missing. Voice in use on the desktop: en_GB-alba-medium (chosen 8 Dec 2026).
"""
import sys
import wave
from pathlib import Path

from piper import PiperVoice

PHRASES = ['go', 'recording', 'wait', 'discarded', 'not in the bowl', 'reset the block', 'rest the leader', 'hands clear',
           'i cannot see the block', 'all done', 'recorder error']

voice = PiperVoice.load(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / '.cache' / 'so100_cues')
out.mkdir(parents=True, exist_ok=True)
n_max = int(sys.argv[3] if len(sys.argv) > 3 else 300)
target = int(sys.argv[4]) if len(sys.argv) > 4 else 0
texts = PHRASES + ['saved %d' % n for n in range(1, n_max + 1)] + ['saved %d of %d' % (n, target) for n in range(1, target + 1)]
done = 0
for t in texts:
    f = out / (t + '.wav')
    if not f.exists():
        with wave.open(str(f), 'wb') as w:
            voice.synthesize_wav(t.replace('saved ', 'saved, ').capitalize() + '.', w)
        done += 1
print('rendered %d new cues into %s' % (done, out))
