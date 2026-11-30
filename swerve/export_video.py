"""Convert one local case's lossless RGB tensor to a playable preview."""
import argparse
from pathlib import Path

from .native.common import load_rgb, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', type=Path, help='Directory containing generation.json and pixels.pt[.gz]')
    p.add_argument('output', type=Path)
    args = p.parse_args()
    import imageio.v2 as imageio

    info = read(args.case/'generation.json')
    if not info:
        p.error('Missing generation.json')
    rgb = load_rgb(args.case).permute(0, 2, 3, 1).numpy()
    imageio.mimwrite(args.output, rgb, fps=info['fps'], codec='libx264', macro_block_size=1)


if __name__ == '__main__':
    main()
