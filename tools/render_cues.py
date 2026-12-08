"""Render the hands-free recorder's spoken cues (episode counts) once, with a Piper voice.

    <python with piper-tts> tools/render_cues.py <voice.onnx> [out_dir] [max_count]

Writes <out_dir>/<n>.wav for n = 1..max_count (default ~/.cache/so100_cues, 300).
auto_episode_node plays <cue_dir>/<n>.wav after the saved chime and falls back to spd-say if the
file is missing. Voice in use on the desktop: en_GB-alba-medium (chosen 8 Dec 2026).
"""
import sys
import wave
from pathlib import Path

from piper import PiperVoice

voice = PiperVoice.load(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / '.cache' / 'so100_cues')
out.mkdir(parents=True, exist_ok=True)
for n in range(1, int(sys.argv[3] if len(sys.argv) > 3 else 300) + 1):
    with wave.open(str(out / ('%d.wav' % n)), 'wb') as w:
        voice.synthesize_wav(str(n) + '.', w)
print('rendered into', out)
