# Scoring asset checklist

Paths below are relative to each cache root, which can be set with the
environment variables documented in [setup](../docs/setup.md).

## LPIPS and VBench

- `torch/hub/checkpoints/alexnet-owt-7be5be79.pth` under
  `SWERVE_METRIC_CACHE` (or `hub/checkpoints/` under `SWERVE_METRIC_TORCH_HOME`).
  [Torchvision AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth)
- `clip_model/ViT-B-32.pt` and `clip_model/ViT-L-14.pt`.
  [OpenAI CLIP checkpoint list](https://github.com/openai/CLIP/blob/main/clip/clip.py)
- `dino_model/facebookresearch_dino_main` (DINO source) and
  `dino_model/dino_vitbase16_pretrain.pth`.
  [DINO](https://github.com/facebookresearch/dino)
- `amt_model/amt-s.pth`.
  [AMT-S](https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth)
- `aesthetic_model/emb_reader/` for the VBench aesthetic head.
  The VBench 0.1.5 aesthetic initializer can fetch it.
  [VBench](https://github.com/Vchitect/VBench)
- `pyiqa_model/musiq_spaq_ckpt-358bb6af.pth`.
  [MUSIQ-SPAQ weights](https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth)

## ViPE 1.2.0

- `torch/hub/geocalib/pinhole.tar`.
  [GeoCalib checkpoint](https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar)
- `torch/hub/droid_slam/droid.pth`.
  [DROID weights used in this environment](https://huggingface.co/ThunderVVV/HaWoR/resolve/main/external/droid.pth)
- Under `huggingface/hub/`, cache the
  [unidepth-v2-vitl14 snapshot](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14/tree/52b349b514bd8b47642f67ac78cb7b5dc5c51dd9),
  including `config.json` and `model.safetensors`.
