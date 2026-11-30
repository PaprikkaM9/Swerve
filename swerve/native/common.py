import gzip
import json
import os

from .assets import INPUTS, ROOT
from .conditioning import build_event_stale_command_schedules, expand_chunk_action_blocks

FPS = 24
CHUNK = 4
GPU_INDEX = 0
OUT = None
METHODS = []
TOTAL = 0


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def events(group):
    for ordinal, event in enumerate(group['event_pose_indices']):
        temporal = group.get('pilot_spec')
        case = dict(group_id=group['group_id'], case_id=group['group_id'] if temporal else f"{group['group_id']}-e{ordinal:02d}",
                    event=event, event_ordinal=ordinal, prompt_index=group['prompt_index'],
                    evaluation_split=group['evaluation_split'])
        if temporal:
            case['setting'] = temporal['setting']
        yield case


def development_group(old='w', new='j', seed=1000, prompt=None, image=None):
    row = read(INPUTS / 'development.json')
    blocks = [old, new, new]
    return dict(row, prompt=prompt if prompt is not None else row['prompt'],
                reference_image=str((ROOT / image).resolve() if image is not None else ROOT / row['reference_image']),
                group_id='development-p000', evaluation_split='development', seed=seed,
                num_latent_frames=12, event_pose_indices=[4],
                requested_commands=expand_chunk_action_blocks(blocks, 4),
                stale_commands_by_event=build_event_stale_command_schedules(blocks, 4), receipt_step=2)


def save_rgb(directory, pixels):
    import torch
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'pixels.pt.gz'
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with gzip.open(temporary, 'wb', compresslevel=1) as stream:
        torch.save(pixels, stream)
    temporary.replace(path)


def load_rgb(directory):
    import torch
    path = directory/'pixels.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=True)
    with gzip.open(directory/'pixels.pt.gz', 'rb') as stream:
        return torch.load(stream, map_location='cpu', weights_only=True)


def summarize():
    # Aggregation is a separate stage; avoid reading many incomplete cases repeatedly.
    return []
