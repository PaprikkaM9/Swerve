# Evaluation scenes

The formal benchmark uses **54 scene prompts** on both backbones.

- **30 original scenes.** We use the 30 released ActionSplice held-out prompts.
  The corresponding fixed HY initial images in this release were synthesized
  by us from those prompts.
- **24 additional scenes.** We wrote these prompts to broaden the coverage
  of the ActionSplice scenes, with 12 indoor and 12 outdoor scenes, then
  synthesized the corresponding HY initial images.
  Museum galleries and workshops offer near indoor landmarks, while quarry
  trails and observatory terraces offer extended outdoor views. Both backbones
  use the same prompts. HY uses a fixed synthetic initial image for each prompt;
  minWM uses its native text and camera-trajectory input.

The HY images are the first complete RGB frames from the 480p T2V generation
using HunyuanVideo-1.5. The manifest records image-generation seeds separately
from evaluation seeds. The 24 added scenes were kept out of corrector training
and checkpoint selection. The original 30 prompts were also the validation
prompts used in the historical local ActionSplice checkpoint selection.

**100-scene evaluation pool.** The 54 formal scenes can be supplemented with 46
image–text pairs selected from Light Interaction’s VBench-I2V subset. The
extension keeps the original VBench captions and 16:9 input images. It was
prepared for larger-scale evaluation; the 46 pairs are a separate cohort from
the formal 54-scene benchmark. The extension protocol uses a preassigned single
event on each added scene.

[Scene manifest](../evaluation/inputs/scenes100.json) records the prompt, cohort,
image path, SHA-256 and, for VBench-I2V, the original image filename and download
URL. The formal protocol files list the experiment seeds, actions, histories
and event timing. Model and dataset terms apply to assets obtained from their
respective upstream projects.

## Fixed HY inputs

The code archive contains the prompts and event schedules. minWM uses these
directly with the camera trajectories in the schedules. For exact HY-WorldPlay
evaluation inputs, extract the companion [`Swerve-HY-fixed-inputs.zip`](https://github.com/login?return_to=https%3A%2F%2Fgithub.com%2FPaprikkaM9%2FSwerve%2Fedit%2Fmain%2Fdocs%2Fscenes.md) into the
repository root. It restores the 54 formal initial images and the development
image used for the example and timing warm-up.

```sh
python -m zipfile -e /path/to/Swerve-HY-fixed-inputs.zip .
python -m swerve.verify_inputs
```

Using the same prompts with newly generated images evaluates the same scenarios
with different initial frames. Use the companion archive to reproduce the
fixed image inputs byte for byte.

## Download the extension images

The 46 VBench-I2V images are external assets. From the repository root, fetch
the exact files listed in the manifest. With the fixed HY inputs also
installed, verify the full evaluation pool.
HY uses these images for `extension` and `expanded`. minWM uses the listed
text prompts and camera trajectories.

```sh
python -m swerve.fetch_extension_images
python -m swerve.verify_inputs --all
```

If you already have the official VBench-I2V crops or Light Interaction's
`sampled_200` folder, supply that image directory instead.

```sh
python -m swerve.fetch_extension_images --from-dir /path/to/VBench/vbench2_beta_i2v/data/crop/16-9
```

Sources: [ActionSplice](https://github.com/PardisTaghavi/ActionSplice),
[Light Interaction](https://arxiv.org/abs/2605.31158),
[VBench-I2V official image suite](https://github.com/Vchitect/VBench/blob/master/vbench2_beta_i2v/README.md),
[download mirror](https://huggingface.co/datasets/dc-ai/vbench_i2v), and
[HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5).
