"""Make the small file that people download, out of a .zap file.

    python tools/compress.py MODEL.zap OUT.zfp [--step 0.07] CALIBRATION.wav...      (needs numpy and scipy)

zipformer-rattle/tools/shrink.py says how. Only how much each layer may be rounded is of this model.
"""
import re, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.append(str(root / 'zipformer-rattle/tools'))
import shrink

# Each kind of layer's step, by the encoder's stack. Out of the change in the words' probabilities when only those
# layers were rounded.
SHARE = {
    'ask': [0.51, 0.36, 0.69, 0.36],
    'conv.down': [0.48, 0.94, 0, 0.62],
    'conv.up': [1.07, 1.70, 0, 0.88],
    'feed1.down': [1.25, 2.00, 1.92, 1.61],
    'feed1.up': [0.61, 0.77, 1.15, 0.47],
    'feed2.down': [1.08, 1.11, 0, 0.60],
    'feed2.up': [0.62, 0.99, 0, 0.57],
    'in': [0.35, 0.46, 1.48, 0.35],
    'mixed': [0.69, 0.55, 0.54, 0.35],
    'out': [0.35, 0.39, 0.57, 0.35],
    'values': [1.33, 0.80, 1.06, 0.44],
}


def share(name):
    if name[0].isdigit():
        stack, kind = re.fullmatch(r'(\d)(?:\.\d+)?\.(\D.*)', name).groups()
        return SHARE[kind][int(stack)]
    return 1.5 if name == 'embed.out' else 0.5


if __name__ == '__main__':
    shrink.main(root / 'build/zap-calibrate', share, (), 0.07)
