# Setup and model downloads

Use Linux, Python 3.11, and a CUDA-capable NVIDIA GPU. Our reference environment
uses PyTorch 2.7.1 / CUDA 12.8 and torchvision 0.22.1. Keep the two inference
environments separate because the upstream projects expose overlapping module
names. Keep ViPE and the other metrics in their own environments as well.

For each model environment, install the reference Torch wheels, then use the
upstream runtime requirements and the corresponding tested version constraints
in [environment](../environment). The minWM upstream requirements also list
training and UI dependencies. The Swerve adapter uses the native Wan pipeline
and its SDPA compatibility path.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
```

## minWM

- Source: [shengshu-ai/minWM](https://github.com/shengshu-ai/minWM), revision
  `df522a26cd4409d3e3e8f269cc98eac069b5df47`. Place the checkout at
  `external/minWM` or set `SWERVE_MINWM_SOURCE`.
- Download [MIN-Lab/minWM](https://huggingface.co/MIN-Lab/minWM) revision
  `02cf0a0c8692119ae81bbd75e91e5dd93e5617f7`,
  `Wan21/Action2V/dmd/model.pt`. Place it at
  `external/minWM/ckpts/Wan21/Action2V/dmd/model.pt` or set
  `SWERVE_MINWM_CHECKPOINT`.
- Place the base [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)
  snapshot (revision `37ec512624d61f7aa208f7ea8140a131f93afc9a`) in
  `external/minWM/Wan21/wan_models/Wan2.1-T2V-1.3B`. Preserve
  `Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`,
  `diffusion_pytorch_model.safetensors`, the base config and the
  `google/umt5-xxl` tokenizer directory.

## HY-WorldPlay

- Source: [Tencent-Hunyuan/HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay),
  revision `1588e1336e842b03b0a7860c654ebd7c46bb065e`. Place the checkout at
  `external/HY-WorldPlay` or set `SWERVE_HY_SOURCE`.
- Action model: [tencent/HY-WorldPlay](https://huggingface.co/tencent/HY-WorldPlay),
  revision `f4c29235647707b571479a69b569e4166f9f5bf8`, file
  `ar_distilled_action_model/model.safetensors`. Place it at
  `models/HY-WorldPlay/ar_distilled_action_model/model.safetensors` or set
  `SWERVE_HY_ACTION`.
- Base model and encoders: follow the upstream `download_models.py`. The
  HunyuanVideo-1.5 base snapshot used revision
  `9b49404b3f5df2a8f0b31df27a0c7ab872e7b038`. Preserve
  `transformer/480p_i2v`, `scheduler`, `vae`,
  `text_encoder/{llm,byt5}`, and `vision_encoder/siglip`, including configs,
  tokenizer files and shards. The SigLIP weights obtained via the upstream
  downloader may require an authorized Hugging Face account. Point
  `SWERVE_HY_BASE` to the complete base tree (default
  `models/HunyuanVideo-1.5`).
- Install HY dependencies using the upstream requirements as a guide. Use the
  Torch/CUDA wheels above and the tested [HY versions](../environment/hy.txt)
  in place of differing pins for the same packages. The default Swerve command
  uses PyTorch attention and launches HY through `torch.distributed.run`.

## Scoring

- **LPIPS, PSNR and VBench.** Use the [metric versions](../environment/metrics.txt).
  AlexNet weights for LPIPS go in the PyTorch hub checkpoint cache, which
  defaults to `models/metrics/torch/hub/checkpoints`. You can supply the
  existing PyTorch cache root via `SWERVE_METRIC_TORCH_HOME`.
  See the [VBench checklist](../environment/scoring-assets.md) for the five
  dimension weights. Set `SWERVE_VBENCH_CACHE` to the VBench cache root.
- **ViPE.** Use [NVIDIA ViPE](https://github.com/nv-tlabs/vipe) 1.2.0, built
  for your CUDA architecture if your environment requires an extension build.
  Keep its GeoCalib, DROID and UniDepth weights in the usual Torch and
  Hugging Face cache layouts beneath `SWERVE_VIPE_CACHE` (default
  `models/vipe`). The exact layout is listed in the
  [scoring checklist](../environment/scoring-assets.md).
