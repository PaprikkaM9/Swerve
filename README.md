<h1 align="center">Swerve, Don’t Wait: In-Flight Action Response for Interactive World Models</h1>
<p align="center">
  <a href="https://arxiv.org/abs/2611.40351"><strong>📄 Paper</strong></a> |
  <a href="https://paprikkam9.github.io/swerve-project/"><strong>🌐 Project Page</strong></a> |
  <a href="#user-content--demos"><strong>🎥 Demo</strong></a> |
  <a href="docs/integration.md#hy-worldplay"><strong>🔌 HY-WorldPlay Support</strong></a> |
  <a href="docs/integration.md#minwm"><strong>🎮 minWM Support</strong></a> |
  <a href="#user-content--evaluation-protocol"><strong>📊 Evaluation</strong></a><br>
  <a href="docs/integration.md#additional-backbones"><strong>🧩 Transfer Guide</strong> (ABot-World-0, Yume1.5, Matrix-Game 2.0 TempleRun, Hunyuan-GameCraft, Astronex)</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40351"><img src="https://img.shields.io/badge/arXiv-2611.40351-b31b1b?logo=arxiv" alt="arXiv 2611.40351"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"></a>
</p>

## 🎥 Demos

<table>
  <thead>
    <tr><th width="50%" align="center">Short Press</th><th width="50%" align="center"><a href="demos/continuous-five-updates.mp4">Continuous Updates (MP4)</a></th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><video src="https://github.com/user-attachments/assets/6da181e5-9a3e-4b4b-a227-6c8d893d7d1f" controls playsinline preload="none" width="420" poster="https://paprikkam9.github.io/swerve-project/assets/short-press-02.jpg" aria-label="Short press: Swap on the left, Swerve on the right"></video></td>
      <td align="center"><video src="https://github.com/user-attachments/assets/3069a31a-26bd-4d0d-bf23-7ed738c9f26c" controls playsinline preload="none" width="420" poster="https://paprikkam9.github.io/swerve-project/assets/continuous-01.jpg" aria-label="Continuous updates: Swap on the left, Swerve on the right"></video></td>
    </tr>
    <tr>
      <td align="center"><img src="docs/demo-methods.svg" width="420" alt="Swap on the left, Swerve (Ours) on the right"></td>
      <td align="center"><img src="docs/demo-methods.svg" width="420" alt="Swap on the left, Swerve (Ours) on the right"></td>
    </tr>
    <tr>
      <td align="center"><img src="docs/demo-short-press-actions.svg" width="420" alt="Backward → Turn left → Backward"></td>
      <td align="center"><img src="docs/demo-continuous-actions.svg" width="420" alt="Forward → Move left → Turn right → Move right → Turn left → Back"></td>
    </tr>
  </tbody>
</table>

## 🧭 Introduction

Interactive video world models generate video one chunk at a time. Users can issue a command at any moment, so new inputs often arrive mid-chunk. By default, new commands take effect at the next chunk boundary. Because this chunk-wise approach applies one action per chunk, the model cannot follow finer-grained actions that last less than a chunk.

**Swerve** is a **training-free**, **plug-and-play** action editor for interactive video world models. It lets a new camera command take effect while the current chunk is still denoising, so the view responds sooner. It also lets actions change at individual latent-frame boundaries, enabling small but essential interactions such as a short keypress.

**Swerve**’s goal is to make existing interactive world models respond faster and feel smoother to control. After all, who hasn’t felt the pain of lag in a game?

This repository provides the **Swerve** inference code and tested adapters for **minWM** and **HY-WorldPlay**, along with setup instructions, backbone integration guides, and tools for running and scoring the benchmark.

## 💡 Highlights

- **Training-free.** Apply new camera commands during inference using the backbone’s pretrained weights. No fine-tuning or learned corrector is required.
- **Frame-level control.** A short press can turn the camera for just part of a chunk. A second command can revise the action again before that same chunk finishes.
- **Support across interactive video world models.** We provide runnable **Swerve** adapters for **minWM** and **HY-WorldPlay**, plus [integration guides](docs/integration.md#additional-backbones) for other backbones (**ABot-World-0**, **Yume1.5**, **Hunyuan-GameCraft**, …).
- **Reproducible evaluation.** We provide the [full evaluation protocol](docs/evaluation.md) and [benchmark inputs](docs/scenes.md), including the prompts, action sequences, update timings, and seeds for the 54-scene benchmark.

## 🚀 Quick Start

Clone the repository and enter its root directory:

```sh
git clone https://github.com/PaprikkaM9/Swerve.git
cd Swerve
```

Try a forward-to-left-turn update on minWM. Follow the [minWM setup](docs/setup.md#minwm)
for the model weights and environment, then run these commands from the repository root.

```sh
python -m swerve.run minwm --old w --new j --out outputs/quickstart
python -m swerve.export_video outputs/quickstart/cases/development-p000-e00/swerve outputs/quickstart/turn.mp4
```

Open `outputs/quickstart/turn.mp4` to see the result. For HY-WorldPlay, see the
[HY setup](docs/setup.md#hy-worldplay) and [evaluation commands](docs/evaluation.md#run-an-evaluation).

## 📦 Released Components

```text
swerve/
├── run.py               # Run an update on minWM or HY-WorldPlay
├── native/              # Sampler adapters, including frame-level control on HY
├── export_video.py      # Export a generated clip to MP4
└── evaluate.py          # Score outputs and summarize results
evaluation/inputs/       # Scene prompts, event manifests, and evaluation splits
environment/             # Backbone and scoring dependencies
docs/
├── integration.md       # Port Swerve to five more backbones (links below)
├── setup.md             # Set up minWM and HY-WorldPlay
├── scenes.md            # Obtain the evaluation inputs
└── evaluation.md        # Run the evaluation protocol
third_party/             # Attribution and license for reused ActionSplice code
```

**Transfer guides by backbone**

- Four-step samplers: [ABot-World-0](docs/integration.md#abot-world-0), [Yume1.5](docs/integration.md#yume15), [Matrix-Game 2.0 (TempleRun)](docs/integration.md#matrix-game-20-templerun).
- Eight-step samplers: [Hunyuan-GameCraft](docs/integration.md#hunyuan-gamecraft), [Astronex](docs/integration.md#astronex-world).

## 🧩 Backbone Integrations

| Backbone | Configuration | Available here |
| --- | --- | --- |
| **minWM** | Wan-Action2V-1.3B, four denoising steps | [Released whole-chunk adapter](swerve/native/minwm.py) |
| **HY-WorldPlay** | 480p autoregressive I2V distill, four steps | [Released whole-chunk adapter](swerve/native/hy.py) and [frame-accurate adapter](swerve/native/temporal.py) |
| **ABot-World-0** | 5B-LF, four steps | [Integration notes](docs/integration.md#abot-world-0) for whole-chunk and frame-accurate transfer |
| **Yume1.5** | 5B, four-step Euler sampler | [Integration notes](docs/integration.md#yume15) for whole-chunk transfer |
| **Matrix-Game 2.0** | TempleRun, four steps | [Integration notes](docs/integration.md#matrix-game-20-templerun) for whole-chunk and frame-accurate transfer |
| **Hunyuan-GameCraft** | Distilled sampler, eight steps | [Integration notes](docs/integration.md#hunyuan-gamecraft) for whole-chunk transfer |
| **Astronex** | Causal sampler, eight steps | [Integration notes](docs/integration.md#astronex-world) for whole-chunk transfer |

The [setup guide](docs/setup.md) lists the upstream revisions, checkpoint files,
and separate Linux/CUDA environments for minWM and HY-WorldPlay. Each adapter
reuses its backbone's original sampler and decoder.

## 🔌 Apply Swerve to a World Model

Use the [integration guide](docs/integration.md) to identify the hook in your
sampling loop, preserve the initial noise and committed history, and resume at
the correct native noise level. It covers stochastic and deterministic
samplers, model-specific action conditioning, frame masks, and repeated
arrivals. The guide links to the exact implementation points in the released
adapters.

## 📊 Evaluation Protocol

The [evaluation protocol](docs/evaluation.md) specifies matched inputs and
history, the action receipt schedules, the baseline definitions, and the
quality and latency metrics. The [scene manifest](evaluation/inputs/scenes100.json)
contains the 54 formal scene prompts and also indexes
46 Light Interaction / VBench-I2V scenes for a 100-scene evaluation pool.
[Scene provenance and downloads](docs/scenes.md) explains how to obtain the
fixed HY inputs and the optional VBench-I2V images.

## 📖 Citation

```bibtex
@misc{duan2026swervedontwaitinflight,
      title={Swerve, Don't Wait: In-Flight Action Response for Interactive World Models},
      author={Moxu Duan and Mengfei Gu and Jingwen Fu and Yuwang Wang},
      year={2026},
      eprint={2611.40351},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.40351},
}
```

## 🤗 Acknowledgements

Swerve builds on the open-source world models listed above. The released
adapters use selected camera-conditioning and sampler helpers derived from
ActionSplice. See [third-party attribution](third_party/ActionSplice.txt) for the
source mapping and license.

## 📄 License

Original Swerve code is available under the [MIT License](LICENSE).
The three files adapted from ActionSplice retain their [Apache-2.0 license](third_party/ActionSplice-LICENSE) and are listed in the [attribution notice](third_party/ActionSplice.txt).
Upstream models and third-party evaluation assets are subject to their respective terms.
