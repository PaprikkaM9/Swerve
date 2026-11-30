# Evaluation protocol

The formal whole-chunk inputs comprise 54 scenes per backbone. In the seen
protocol, each scene has three independent action switches with matched
committed history, prompt, random seed and initial noise across methods.
The unseen protocol uses the frozen unseen-action list in a separate manifest.
The added 46 Light Interaction / VBench-I2V scenes are available as a separate
extension protocol. HY also supports single-boundary, short-press and
two-arrival settings. The action information takes effect only at its
configured arrival during denoising.

For the main whole-chunk test, the chunk has four latent frames, the solver
uses four evaluations, the request arrives after two, and the retention
coefficient is 0.5. The native resolutions are 832 × 480, 16 FPS for minWM and
24 FPS for HY. Each event starts from the same committed history for all
compared methods. Full restarts from the same noise with the revised action.
The frame-accurate Full reference additionally protects the prefix. The HY
second-update Swerve arm uses five total current-chunk evaluations with the
second action revealed at the prescribed arrival.

## Scene and event manifests

| Protocol | Schedule |
| --- | --- |
| `seen` | 54 formal scenes × 3 whole-chunk switches, 162 events per backbone. |
| `unseen` | 54 formal scenes × 1 held-out action switch, 54 events per backbone. |
| `extension` | 46 Light Interaction / VBench-I2V scenes × 1 whole-chunk switch, 46 events. |
| `expanded` | The formal seen cohort and the extension cohort, 100 scenes and 208 events. |
| `temporal` | HY single-boundary updates at three offsets, short presses and same-chunk second updates, 270 events over 54 scenes. |
| `ablation` | The seen schedule with the released 3R variants. |

The [scene index](../evaluation/inputs/scenes100.json) stores inputs and
provenance. The [event manifests](../evaluation/inputs/protocols/) store seeds,
history, action conditions and receipt positions for the individual events.

## Run an evaluation

From the repository root, follow the [setup guide](setup.md) for your backbone
and scoring environments. Check the inputs and preview the event schedule.
`--plan` works before model weights are installed.

```sh
python -m swerve.verify_inputs --metadata-only
python -m swerve.run minwm --protocol seen --plan
```

In the **minWM environment**, generate and time the same protocol in the same
output directory.

```sh
python -m swerve.run minwm --protocol seen --phase generation --out outputs/minwm-seen
python -m swerve.run minwm --protocol seen --phase timing --out outputs/minwm-seen
```

For **HY-WorldPlay**, install the [fixed HY inputs](scenes.md#fixed-hy-inputs)
and use the single-GPU distributed launcher. The example runs the frame-accurate
protocol. For `extension` or `expanded`, also [fetch the external VBench-I2V
images](scenes.md#download-the-extension-images).

```sh
python -m torch.distributed.run --standalone --nproc_per_node=1 -m swerve.run \
  hy --protocol temporal --phase generation --out outputs/hy-temporal
python -m torch.distributed.run --standalone --nproc_per_node=1 -m swerve.run \
  hy --protocol temporal --phase timing --out outputs/hy-temporal
```

For HY whole-chunk evaluation, use `--protocol seen` and a new output directory.
Use a fresh directory for each protocol or method subset. To check one scene
first, add `--limit-scenes 1` to both generation and timing. Keep `full_rollback`
for whole-chunk or `full_prefix_clamped` for frame-accurate scoring if you set
`--methods` explicitly. Fidelity and response scoring need the matched Full
result, and Speedup needs Wait.

Point the scoring commands at the same output directory. Run `quality` and
`vbench` in the **metrics environment**, then `pose`, `response`, and `report`
in the **ViPE environment**.

```sh
out=outputs/minwm-seen  # or outputs/hy-temporal
python -m swerve.evaluate --out "$out" quality
python -m swerve.evaluate --out "$out" vbench

# Activate the ViPE environment before continuing.
python -m swerve.evaluate --out "$out" pose
python -m swerve.evaluate --out "$out" response
python -m swerve.evaluate --out "$out" report
```

The report writes per-event records and per-method summaries to
`evaluation.json` in that directory. The entry points above cover Swerve and
the reference and training-free baselines. Run the learned ActionSplice
comparison with its upstream implementation.

## Baselines and timing

- **Full** restarts the active chunk from the same noise under the new action.
  The frame-accurate Full reference also protects the prefix during sampling.
- **Wait** takes up the action in the next chunk. **Swap** switches the action
  condition in the current trajectory without rebuilding its latent state.
- **Partial rollback** rewinds one native evaluation before continuing with the
  new action. **Re-noising** adds fresh noise to the latest clean prediction
  at the protocol's native restart level before continuing under the new action.
- **ActionSplice** is the learned comparison in the paper. Its training
  procedure is documented by the [upstream repository](https://github.com/PardisTaghavi/ActionSplice).

Timing uses one development warm-up and five repeats per scheduled method–event,
with method order shuffled per repeat. Formal generation and timing use the
native causal VAE cache. Shared history is decoded before receipt. Time the
new-chunk decode and CPU RGB delivery under the same conditions for all methods.
The report aggregates numeric metrics within scene and then across scenes.
ViPE and VBench run separately from generation and timing.

## Metrics

- **Fidelity.** LPIPS (AlexNet) and PSNR use the matching Full result.
  Next is LPIPS on the following chunk. Frame-accurate updates score prefix
  and suffix separately. The temporal scorer exports two separately named
  boundary metrics. `boundary_latent_nmse` is the normalized latent-change
  MSE with denominator floor `1e-8`, as described in the appendix.
  `boundary_rgb_l1` is the RGB-frame L1 boundary variant used in the
  ActionSplice ICLR-aligned re-score. These columns are distinct.
- **Visual quality.** VBench averages subject and background consistency,
  motion smoothness, aesthetic quality, and imaging quality.
- **Response quality without Full.** The report also exposes the ViPE
  rotation error in radians and squared translation error against the
  commanded trajectory. Undefined translation scale is reported separately
  from zero error.
- **Latency.** Pixel records delivery to CPU RGB after native decoding.
  First adds the responding frame's playback offset to its chunk's delivery
  time. RT adds the remaining playback of the preceding chunk, playback
  stall from any extra evaluations, and the offset of the response from the
  start of the active chunk. A response in the next chunk includes the whole
  active chunk's playback time. Speedup uses the reported First for Wait
  divided by the reported First for the method. The separately named paired
  statistic uses per-event ratios.

## Response detection and missing times

ViPE estimates camera motion from the lossless frames. We smooth the signed
velocity with a centered three-frame filter. The onset requires the requested
direction and at least 50% of valid Full reference motion for two consecutive
RGB frames. Wait begins searching at the next chunk for whole-chunk updates.
Short presses count only when both the press and the return are detected.
Rotation and translation use their respective signed motion signals. A
translation comparison requires an identifiable scale in the shared history.

- **Window censoring.** If the poses and reference are valid but the method
  does not satisfy the detector within the observation window, record
  `window_no_response` and leave First missing. This can occur when Wait,
  Swap or other comparison methods keep following the previous action.
  It is particularly common for Swap in short presses. Each method can
  incur misses independently.
- **Measurement uncertainty.** Invalid poses, an undefined translation
  scale, and insufficient reference motion have their own flags. Their
  events remain in the scheduled denominator.
- **Aggregation.** First and RT use the valid detected subset of each method.
  The detection rate uses confirmed detections over all scheduled events.
  Fidelity, VBench and valid Pixel readings are evaluated independently of
  detection. Only an explicitly paired statistic requires all methods in
  that particular comparison to have a valid detected time. For pairwise
  Speedup, that means Wait and the method in question. We also count events
  where a method responds while Wait is window-censored. Missing latencies
  stay missing in both per-event records and summaries.
