"""Fetch the 46 optional VBench-I2V images and verify their SHA-256 hashes."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .native.assets import INPUTS, ROOT
from .native.common import read


def download(url):
    for attempt in range(2):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 1:
                raise


def fetch(row, source):
    destination = ROOT / row['image']
    expected_hash = row['image_sha256']
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash:
        return

    if source is None:
        image = download(row['image_url'])
    else:
        image = (source / row['image_filename']).read_bytes()
    if hashlib.sha256(image).hexdigest() != expected_hash:
        raise ValueError(f'SHA-256 mismatch for {row["image_filename"]}')

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(image)
            file.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-dir', type=Path,
                        help='Use a local directory of VBench-I2V 16:9 crops')
    args = parser.parse_args()
    scenes = read(INPUTS / 'scenes100.json')['scenes']
    extension = [row for row in scenes if row['cohort'] == 'vbench_i2v']
    if len(extension) != 46:
        parser.error(f'Expected 46 extension images, found {len(extension)}')

    for index, row in enumerate(extension, start=1):
        try:
            fetch(row, args.from_dir)
        except (OSError, ValueError) as error:
            raise SystemExit(f'{row["scene_id"]}: {error}\n'
                             'Retry to resume, or use --from-dir with local crops.') from error
        print(f'[{index}/{len(extension)}] Verified {row["scene_id"]}', flush=True)


if __name__ == '__main__':
    main()
