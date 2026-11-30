# Adapted from ActionSplice (Apache-2.0); see third_party/ActionSplice.txt.
from __future__ import annotations
from typing import Sequence
import numpy as np

TRANSLATION_STEP = 0.08
ROTATION_STEP_RADIANS = np.deg2rad(3.0)
VALID_ACTIONS = frozenset({"w", "s", "a", "d", "u", "dn", "j", "l", "i", "k", "noop"})

# HY-World 1.5 combines one of nine translation labels with one of nine
# rotation labels as ``translation * 9 + rotation``.  CST schedules use only
# elementary controls, so their exact upstream labels can be written without
# importing ``hyvideo.generate`` (which initializes CUDA at module import).
HYWORLD15_ELEMENTARY_ACTION_LABELS = {
    "noop": 0,
    "w": 9,
    "s": 18,
    "d": 27,
    "a": 36,
    "l": 1,
    "j": 2,
    "i": 3,
    "k": 4,
}


def expand_chunk_action_blocks(
    blocks: Sequence[str],
    chunk_size: int,
) -> list[str]:
    """Expand one action per chunk into pose-transition commands."""
    if chunk_size <= 0 or not blocks:
        raise ValueError("Action blocks and chunk_size must be positive")
    invalid = sorted(set(blocks) - VALID_ACTIONS)
    if invalid:
        raise ValueError(f"Unknown camera actions: {invalid}")
    commands: list[str] = []
    for index, action in enumerate(blocks):
        commands.extend([action] * (chunk_size - 1 if index == 0 else chunk_size))
    return commands


def build_event_stale_command_schedules(
    blocks: Sequence[str],
    chunk_size: int,
) -> dict[int, list[str]]:
    """Build a history-anchored stale trajectory for every later chunk.

    Each schedule follows the requested trajectory through the preceding
    committed pose, then extends the previous action across the active chunk.
    This avoids the absolute-pose drift produced by one globally shifted path.
    """
    requested = expand_chunk_action_blocks(blocks, chunk_size)
    schedules: dict[int, list[str]] = {}
    for block_index in range(1, len(blocks)):
        start_pose = block_index * chunk_size
        command_start = start_pose - 1
        stale = list(requested)
        stale[command_start : command_start + chunk_size] = [blocks[block_index - 1]] * chunk_size
        schedules[start_pose] = stale
    return schedules


def _rotation_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rotation_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _apply_action(c2w: np.ndarray, action: str) -> np.ndarray:
    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Unknown camera action {action!r}; expected one of {sorted(VALID_ACTIONS)}"
        )

    updated = c2w.copy()
    rotation = updated[:3, :3]

    if action == "j":
        updated[:3, :3] = rotation @ _rotation_y(-ROTATION_STEP_RADIANS)
    elif action == "l":
        updated[:3, :3] = rotation @ _rotation_y(ROTATION_STEP_RADIANS)
    elif action == "i":
        updated[:3, :3] = rotation @ _rotation_x(ROTATION_STEP_RADIANS)
    elif action == "k":
        updated[:3, :3] = rotation @ _rotation_x(-ROTATION_STEP_RADIANS)
    elif action in {"w", "s", "a", "d", "u", "dn"}:
        local_delta = {
            "w": np.array([0.0, 0.0, TRANSLATION_STEP]),
            "s": np.array([0.0, 0.0, -TRANSLATION_STEP]),
            "a": np.array([-TRANSLATION_STEP, 0.0, 0.0]),
            "d": np.array([TRANSLATION_STEP, 0.0, 0.0]),
            "u": np.array([0.0, -TRANSLATION_STEP, 0.0]),
            "dn": np.array([0.0, TRANSLATION_STEP, 0.0]),
        }[action]
        updated[:3, 3] += rotation @ local_delta

    return updated


def commands_to_viewmats(commands: Sequence[str]) -> np.ndarray:
    """Convert N-1 actions into N world-to-camera matrices."""
    c2w = np.eye(4, dtype=np.float64)
    poses = [c2w.copy()]
    for action in commands:
        c2w = _apply_action(c2w, action)
        poses.append(c2w.copy())
    return np.stack([np.linalg.inv(pose) for pose in poses]).astype(np.float32)


def commands_to_hyworld15_actions(commands: Sequence[str]) -> np.ndarray:
    """Convert pose-transition commands to official HY-World 1.5 labels.

    The first latent pose has no incoming transition and therefore uses the
    no-op label, matching ``hyvideo.generate.pose_to_input``.
    """
    unsupported = sorted(set(commands) - set(HYWORLD15_ELEMENTARY_ACTION_LABELS))
    if unsupported:
        raise ValueError(f"HY-World 1.5 does not define elementary CST labels for {unsupported}")
    return np.asarray(
        [0, *[HYWORLD15_ELEMENTARY_ACTION_LABELS[value] for value in commands]],
        dtype=np.int64,
    )


def make_intrinsics(
    num_frames: int,
    fx: float = 0.5,
    fy: float = 0.5,
    cx: float = 0.5,
    cy: float = 0.5,
) -> np.ndarray:
    intrinsic = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return np.repeat(intrinsic[None], num_frames, axis=0)
