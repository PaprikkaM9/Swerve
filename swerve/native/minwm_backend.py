from dataclasses import dataclass
import torch

@dataclass
class NoisePlan:
    initial: torch.Tensor
    transitions: list[list[torch.Tensor]]
    renoise: torch.Tensor


def make_noise_plan(backend, task):
    """Local RNG, shared across methods and receipts. No global RNG side effects.

    Draw release-length initial noise then per-chunk transition banks. Only then
    draw the appended chunk. Re-noising has a separate fixed Gaussian stream.
    CPU and CUDA streams are not assumed to produce identical samples.
    """
    gen = torch.Generator(device=backend.device).manual_seed(task["seed"])
    b = task["chunk_size"]
    k = task["denoising_steps"]
    base_frames = task["release_num_latent_frames"]

    def draw(frames):
        return torch.randn((1, frames, *backend.latent_shape), generator=gen,
                           device=backend.device, dtype=backend.dtype)

    initial = draw(base_frames)
    banks = [[draw(b) for _ in range(k - 1)] for _ in range(base_frames // b)]
    for _ in range((task["num_latent_frames"] - base_frames) // b):
        initial = torch.cat((initial, draw(b)), dim=1)
        banks.append([draw(b) for _ in range(k - 1)])
    extra_gen = torch.Generator(device=backend.device).manual_seed(task["seed"] + 1_000_003)
    extra = torch.randn((1, b, *backend.latent_shape), generator=extra_gen,
                        device=backend.device, dtype=backend.dtype)
    return NoisePlan(initial, banks, extra)


class MinWMBackend:
    name = "minwm_wan_action2v"
    latent_shape = (16, 60, 104)
    temporal_factor = 4

    def __init__(self, root, checkpoint, config, *, attention="native"):
        from .minwm_support import _prepend_minwm_paths, load_wan_pipeline, minwm_commit
        _prepend_minwm_paths(root)
        if attention == "sdpa":
            from .sdpa_compat import install
            install()
        self.pipeline, self.config, self.device = load_wan_pipeline(
            root, config, checkpoint, low_memory=True)
        self.pipeline.eval()
        self.dtype = torch.bfloat16
        self.attention = attention
        self.revision = minwm_commit(root)
        self.checkpoint = str(checkpoint)

    def reset(self, task, noise):
        from .minwm_support import _reset_pipeline_caches
        from .conditioning import commands_to_viewmats, make_intrinsics
        p = self.pipeline
        if p.independent_first_frame or int(p.num_frame_per_block) != task["chunk_size"]:
            raise ValueError("Expected independent_first_frame=False and chunk_size=4")
        if len(p.denoising_step_list) != task["denoising_steps"]:
            raise ValueError("Sampler steps do not match task")
        self.task = task
        self.conditions = p.text_encoder(text_prompts=[task["prompt"]])
        _reset_pipeline_caches(p, noise)
        self.views = {name: torch.from_numpy(commands_to_viewmats(task[key])).unsqueeze(0).to(
            device=self.device, dtype=self.dtype) for name, key in (
                ("old", "stale_commands"), ("new", "requested_commands"), ("wait", "wait_commands"))}
        self.intrinsics = torch.from_numpy(make_intrinsics(task["num_latent_frames"])).unsqueeze(0).to(
            device=self.device, dtype=self.dtype)
        p.vae.model.clear_cache()

    def synchronize(self):
        torch.cuda.synchronize(self.device)

    def _forward(self, x, timestep_value, start, condition):
        p = self.pipeline
        timestep = torch.ones(x.shape[:2], device=self.device, dtype=torch.int64) * timestep_value
        return p.generator(
            noisy_image_or_video=x, conditional_dict=self.conditions, timestep=timestep,
            kv_cache=p.kv_cache1, crossattn_cache=p.crossattn_cache,
            prope_kv_cache=p.prope_kv_cache1, current_start=start * p.frame_seq_length,
            viewmats=self.views[condition][:, start:start + x.shape[1]],
            Ks=self.intrinsics[:, start:start + x.shape[1]],
        )[1]

    def predict(self, x, step, start, condition):
        return self._forward(x, self.pipeline.denoising_step_list[step], start, condition)

    def commit(self, prediction, start, condition):
        self._forward(prediction, self.pipeline.args.context_noise, start, condition)

    def add_noise(self, clean, noise, step):
        p = self.pipeline
        timestep = p.denoising_step_list[step] * torch.ones(
            clean.shape[0] * clean.shape[1], device=self.device, dtype=torch.long)
        return p.scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), timestep).unflatten(
            0, clean.shape[:2])

    def clean_scale(self, step):
        # Match the native scheduler's nearest-timestep lookup exactly. Called
        # before receipt, outside the measured correction interval.
        scheduler = self.pipeline.scheduler
        timestep = float(self.pipeline.denoising_step_list[step])
        index = (scheduler.timesteps.detach().cpu() - timestep).abs().argmin().item()
        return 1 - float(scheduler.sigmas[index])

    def decode(self, latents):
        self.pipeline.vae.model.clear_cache()
        return (self.pipeline.vae.decode_to_pixel(latents, use_cache=False) * .5 + .5).clamp(0, 1)

    def pixel_boundary(self, latent_count):
        return 0 if latent_count == 0 else 1 + 4 * (latent_count - 1)

    def metadata(self):
        return dict(backend=self.name, device=torch.cuda.get_device_name(self.device),
                    dtype=str(self.dtype), torch_version=torch.__version__,
                    minwm_revision=self.revision, checkpoint=self.checkpoint,
                    attention=self.attention,
                    timesteps=self.pipeline.denoising_step_list.cpu().tolist(),
                    low_memory=True, real_model_validated=False,
                    note="Successful execution alone does not establish native sampler parity.")
