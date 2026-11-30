"""Check the exact evaluation images and protocol scene references."""
import argparse
from collections import Counter
import hashlib

from .native.assets import INPUTS, ROOT
from .native.common import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--all', action='store_true',
                       help='Also verify all 46 external VBench-I2V images')
    scope.add_argument('--metadata-only', action='store_true',
                       help='Verify the scene manifests and event references without image files')
    args = parser.parse_args()
    plan = read(INPUTS/'scenes100.json')
    index = {row['scene_id']:row for row in plan['scenes']}
    counts = Counter(row['cohort'] for row in index.values())
    if len(index) != 100 or counts != dict(actionsplice=30,additional=24,vbench_i2v=46):
        raise ValueError(f'Invalid scene cohorts: {counts}')
    for path in sorted((INPUTS/'protocols').glob('*.json')):
        for group in read(path)['groups']:
            if group['evaluation_split'] == 'development':
                continue
            scene = index[group['scene_id']]
            if group['prompt'] != scene['prompt']:
                raise ValueError(f'Prompt drift in {path.name}: {group["scene_id"]}')
            if group['reference_image'] and group['reference_image'] != scene['image']:
                raise ValueError(f'Image drift in {path.name}: {group["scene_id"]}')
    print(f'Verified scene metadata and protocol references for {len(index)} scenes')
    if args.metadata_only:
        return

    install_help = '\nExtract Swerve-HY-fixed-inputs.zip into the repository root first.'
    development = ROOT / read(INPUTS/'development.json')['reference_image']
    if not development.is_file():
        raise SystemExit(f'Missing HY development image: {development}{install_help}')
    image_counts = Counter()
    for row in index.values():
        if row['cohort'] == 'vbench_i2v' and not args.all:
            continue
        filename = ROOT/row['image']
        if not filename.is_file():
            message = f'Missing image for {row["scene_id"]}: {filename}'
            if row['cohort'] == 'vbench_i2v':
                message += '\nRun python -m swerve.fetch_extension_images first.'
            else:
                message += install_help
            raise SystemExit(message)
        if hashlib.sha256(filename.read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError(f'Incorrect image bytes for {row["scene_id"]}: {filename}')
        image_counts[row['cohort']] += 1
    print(f'Verified {sum(image_counts.values())} evaluation images ({dict(image_counts)}) '
          'and found the HY development image')


if __name__ == '__main__':
    main()
