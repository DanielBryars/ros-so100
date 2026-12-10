"""Which face of the Duplo block is up, from the overhead picture: the direction between the average
studs-up and the average hollow-up block, on the block cut out, turned level and with its shading taken
off (perception.block_face). Fitted on 10 Dec 2026 to 61 studs-up and 24 hollow-up blocks (the first frames
of the 49 real demonstrations and the pictures before the trials of 10 Dec); leaving each out in turn,
none is on the wrong side and the nearest lies 0.11 from the middle (E29).

Scores on those pictures: studs up 0.13 to 0.66, hollow up -0.54 to -0.16; a block on its side -0.07, -0.05, 0.10.
Regenerate when the block, the camera or the light changes."""
import base64
import numpy as np

SHAPE = (24, 54)        # rows 4..27, columns 5..58 of the 32 x 64 patch
SIGMA = 3.0             # px: the patch minus its Gaussian blur
OFFSET = -0.234538
STUDS_ABOVE, HOLLOW_BELOW = 0.06, -0.12      # between them: not clear (a block on its side lands here)
WEIGHTS = np.frombuffer(base64.b64decode(
    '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'
), np.float32).reshape(SHAPE)
