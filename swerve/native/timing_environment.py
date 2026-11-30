import os
from datetime import datetime, timezone

POLICY = 'one measured CUDA device; same timing policy for each paired method'


def snapshot(index):
    import torch
    return dict(device_index=index, device=torch.cuda.get_device_name(index),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                utc=datetime.now(timezone.utc).isoformat())
