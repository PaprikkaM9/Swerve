# Adapted from ActionSplice (Apache-2.0); see third_party/ActionSplice.txt.
from __future__ import annotations
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Sequence
from .conditioning import commands_to_viewmats, commands_to_hyworld15_actions, make_intrinsics

@dataclass(frozen=True)
class HYWorldPlayCondition:
    """Full latent-frame camera and discrete-action trajectory."""

    viewmats: Any
    intrinsics: Any
    actions: Any

    def validate(self, *, batch_size: int, frame_count: int) -> None:
        expected = (
            ("viewmats", self.viewmats, (4, 4)),
            ("intrinsics", self.intrinsics, (3, 3)),
        )
        for name, tensor, tail in expected:
            if tensor.ndim != 4 or tuple(tensor.shape[-2:]) != tail:
                raise ValueError(f"{name} must have shape [B,T,{tail[0]},{tail[1]}]")
            if int(tensor.shape[0]) != batch_size or int(tensor.shape[1]) < frame_count:
                raise ValueError(f"{name} does not cover the latent rollout")
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [B,T]")
        if int(self.actions.shape[0]) != batch_size or int(self.actions.shape[1]) < frame_count:
            raise ValueError("actions do not cover the latent rollout")


def _initialize_text_caches(
    *,
    pipeline: Any,
    prompt_embeds: Any,
    prompt_mask: Any,
    vision_states: Any,
    task_type: str,
    extra_kwargs: dict[str, Any],
    device: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    import torch

    pipeline.init_kv_cache()
    positive_index = 1 if pipeline.do_classifier_free_guidance else 0

    def build(index: int, cache: list[dict[str, Any]]) -> list[dict[str, Any]]:
        text_extra = {
            "byt5_text_states": extra_kwargs["byt5_text_states"][index, None, ...],
            "byt5_text_mask": extra_kwargs["byt5_text_mask"][index, None, ...],
        }
        timestep = torch.tensor([0], device=device, dtype=prompt_embeds.dtype)
        with _autocast_context(pipeline, device):
            return pipeline.transformer(
                bi_inference=False,
                ar_txt_inference=True,
                ar_vision_inference=False,
                timestep_txt=timestep,
                text_states=prompt_embeds[index, None, ...],
                encoder_attention_mask=prompt_mask[index, None, ...],
                vision_states=vision_states[index, None, ...],
                mask_type=task_type,
                extra_kwargs=text_extra,
                kv_cache=cache,
                cache_txt=True,
            )

    positive = build(positive_index, pipeline._kv_cache)
    negative = build(0, pipeline._kv_cache_neg) if pipeline.do_classifier_free_guidance else None
    return positive, negative


def _build_context_caches(
    *,
    pipeline: Any,
    output: Any,
    cond_latents: Any,
    start_frame: int,
    condition: HYWorldPlayCondition,
    task_type: str,
    timesteps: Any,
    positive_text_cache: list[dict[str, Any]],
    negative_text_cache: list[dict[str, Any]] | None,
    history_selector: Callable[..., Sequence[int]],
) -> tuple[tuple[list[dict[str, Any]], list[dict[str, Any]] | None], list[int]]:
    import torch

    if start_frame == 0:
        return (
            _copy_cache(positive_text_cache),
            _copy_optional_cache(negative_text_cache),
        ), []
    selected = list(
        history_selector(
            condition.viewmats[0].detach().cpu().numpy(),
            start_frame,
            memory_frames=20,
            temporal_context_size=12,
            pred_latent_size=4,
            points_local=pipeline.points_local,
            device=output.device,
        )
    )
    selected = sorted({int(value) for value in selected if int(value) < start_frame})
    if not selected:
        raise RuntimeError("HY-WorldPlay selected no committed context frames")
    context = torch.cat(
        [output[:, :, selected], cond_latents[:, :, selected]],
        dim=1,
    )
    timestep = torch.full(
        (len(selected),),
        14,
        device=output.device,
        dtype=timesteps.dtype,
    )

    def build(cache: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with _autocast_context(pipeline, output.device):
            return pipeline.transformer(
                bi_inference=False,
                ar_txt_inference=False,
                ar_vision_inference=True,
                hidden_states=context,
                timestep=timestep,
                timestep_r=None,
                mask_type=task_type,
                return_dict=False,
                viewmats=condition.viewmats[:, selected].to(pipeline.target_dtype),
                Ks=condition.intrinsics[:, selected].to(pipeline.target_dtype),
                action=condition.actions[:, selected].to(pipeline.target_dtype),
                kv_cache=_copy_cache(cache),
                cache_vision=True,
                rope_temporal_size=len(selected),
                start_rope_start_idx=0,
            )

    return (
        build(positive_text_cache),
        build(negative_text_cache) if negative_text_cache is not None else None,
    ), selected


def _scheduler_sigmas(scheduler: Any, timesteps: Any) -> Any:
    import torch

    sigmas = scheduler.sigmas
    if int(sigmas.numel()) != int(timesteps.numel()) + 1:
        raise ValueError("HY scheduler sigma/timestep geometry is inconsistent")
    return sigmas.to(device=timesteps.device, dtype=torch.float32)


def _euler_step(active: Any, flow: Any, sigmas: Any, step_index: int) -> Any:
    dt = sigmas[step_index + 1] - sigmas[step_index]
    return (active.float() + flow.float() * dt).to(active.dtype)


def _copy_cache(cache: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(layer) for layer in cache]


def _condition_to_device(
    condition: HYWorldPlayCondition,
    device: Any,
) -> HYWorldPlayCondition:
    return HYWorldPlayCondition(
        viewmats=condition.viewmats.to(device),
        intrinsics=condition.intrinsics.to(device),
        actions=condition.actions.to(device),
    )


def _copy_optional_cache(
    cache: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    return None if cache is None else _copy_cache(cache)


def _autocast_context(pipeline: Any, device: Any) -> Any:
    import torch

    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(
        device_type="cuda",
        dtype=pipeline.target_dtype,
        enabled=bool(getattr(pipeline, "autocast_enabled", True)),
    )


def condition_from_commands(commands: list[str]) -> HYWorldPlayCondition:
    import torch

    frame_count = len(commands) + 1
    return HYWorldPlayCondition(
        viewmats=torch.from_numpy(commands_to_viewmats(commands)).unsqueeze(0),
        intrinsics=torch.from_numpy(
            make_intrinsics(frame_count, fx=0.5050505, fy=0.89786756)
        ).unsqueeze(0),
        actions=torch.from_numpy(commands_to_hyworld15_actions(commands)).unsqueeze(0),
    )
