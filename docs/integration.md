# Integrating Swerve

Swerve is an inference-time update for chunk-autoregressive video world models.
The host owns the input queue, committed video history, and native sampler.
Add the update hook between denoiser evaluations of the active chunk, before
the updated frames are committed or displayed.

## State to retain per active chunk

| State | Why the adapter needs it |
| --- | --- |
| Chunk-start noisy latent | Replay the first prediction from the same initial state. |
| First and latest clean predictions under the current action | Estimate the refinement already computed since the first evaluation. |
| Native schedule, noise or solver state | Re-enter the native sampler at a valid level after the rewrite. |
| Committed history and cache boundary | Preserve emitted frames and rebuild any action-dependent context for the active chunk. |
| Completed evaluation count and action timestamps | Reveal each action at its receipt boundary and trace the evaluations used for it. |

Keep these values in the backbone's own latent layout. If the denoiser returns
flow or velocity, use the backbone's conversion to a clean prediction before
doing the refinement arithmetic.

## When a new action arrives

1. **Build the revised condition.** Convert the input event to the backbone's
   control format at receipt. Keep committed history fixed. Refresh retrieval
   or context caches whose inputs depend on the revised action.
2. **Rewrite.** Evaluate the original chunk-start latent at the first native
   noise level using the revised condition. Convert this output to a clean
   prediction, `new_anchor`.
3. **Retain.** In clean-prediction space compute
   `proxy = new_anchor + lambda * (old_latest_clean - old_first_clean)`.
   The released minWM and HY settings use `lambda = 0.5`. For a frame-level
   boundary, preserve the protected prefix in the re-entry proxy using the
   current trajectory's clean prediction at those latent indices.
4. **Reallocate.** Put the proxy at the chosen native re-entry level. Use the
   stored transition noise where the sampler draws it explicitly. For the
   deterministic flow adapters, use the noise implied by the latest state and
   clean prediction in the sampler's parameterization. Update the solver's
   step index and any multistep history as required by that solver. Continue
   the remaining evaluations with the new action.
5. **Commit and decode.** Use the backbone's native rollout and decoder to
   deliver the new frames and update committed history. Keep evaluator clocks
   outside the editing interface so deployment can use its own delivery path.

For the released four-step whole-chunk adapters, an action received after
evaluation 2 uses evaluations 1 and 4 after arrival. The tested eight-step
whole-chunk configuration receives the action after evaluation 4, then uses
evaluations 1, 6, 7 and 8. These indices are one-based. Derive a separate
valid schedule when integrating a different solver or receipt policy.

## Released adapters

### minWM

The [minWM update loop](../swerve/native/minwm.py#L42) keeps the native
transition noise bank and calls the existing scheduler to re-noise the proxy.
The [minWM backend](../swerve/native/minwm_backend.py#L37) provides the native
model call, camera conditioning, clean-latent commit and VAE decode. Its
adapter uses the four-step Wan-Action2V-1.3B checkpoint.

### HY-WorldPlay

The [HY update loop](../swerve/native/hy.py#L66) converts flow outputs to clean
predictions and derives re-entry noise from the interrupted trajectory. A new
camera pose sequence can change which history frames native retrieval selects.
The stored history stays fixed while the active chunk's pose-dependent context
is rebuilt.

The [HY frame-accurate hook](../swerve/native/temporal.py#L5) shows how to mask
the protected prefix and invoke `receive` at each action boundary. For a second
arrival within the same chunk, use the first prediction and latest prediction
of the trajectory established by the first update as the new refinement pair.
The released second-update policy executes five current-chunk evaluations and
reveals the second action only at its configured receipt point.

Use the [installation and model guide](setup.md) for both released adapters.

## Additional backbones

These integration recipes describe the native sampling paths we used for
transfer experiments.

### ABot-World-0

In the four-step 5B-LF rollout, assemble the native action context for the
three active latents. For frame-accurate edits, replace the context slices for
the editable latents and copy the protected prefix into the re-entry proxy.
Re-noise the proxy with the saved native draw at the resume level, then use
the native clean-latent KV commit and cached decoder. Whole-chunk and
frame-accurate transfer were evaluated.
[Upstream ABot-World](https://github.com/amap-cvlab/ABot-World)

### Yume1.5

Within the four-step Euler window of the 5B generator, keep the visual prefix
and per-token mask fixed. Re-encode the action caption at receipt and replay
the first native flow prediction with that text context. Form the proxy on
the active latent slice, recover the implied noise from the old trajectory,
then perform the last Euler evaluation at the native noise level. Concatenate
the unchanged prefix before returning the window. Whole-chunk transfer was
evaluated. [Upstream Yume project](https://stdstu12.github.io/YUME-Project/)

### Matrix-Game 2.0 TempleRun

Use the four-step TempleRun checkpoint. Translate each editable latent span to
its RGB-frame range before updating the seven-channel keyboard condition.
The evaluated controls used channel 0 for the auto-run state and channels 3
and 4 for the two turns. Preserve the image condition and the earlier
keyboard spans. Use the saved native transition noise for re-entry and retain
the native clean KV commit and streaming VAE. Whole-chunk and frame-accurate
transfer were evaluated. [Upstream Matrix-Game 2.0](https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-2)

### Hunyuan-GameCraft

Use the eight-step distilled sampler and receive the update after evaluation
4. Preserve the already committed history and the chunk-start solver state.
Recompute the first flow prediction with the revised native camera controls,
put the clean proxy at level 6, and restart the solver's step index and
multistep buffers for that level. Finish with native evaluations 6–8 and the
native decoder. Whole-chunk transfer was evaluated.
[Upstream Hunyuan-GameCraft](https://github.com/Tencent-Hunyuan/Hunyuan-GameCraft-1.0)

### Astronex-World

Use the eight-step causal path. Keep the native frame-aligned controls and
committed visual history, then expose the revised control segment after
evaluation 4 of the active chunk. Save the initial state and the first and
fourth clean predictions, re-enter the native causal solver at level 6 after
Rewrite and Retain, and let its native decode path emit the updated frames.
Whole-chunk transfer was evaluated.
[Upstream Astronex-World](https://world.astronex.com.cn/)

## Validate a new adapter

- Replay the same seed, initial chunk noise and committed history in the
  untouched backbone and the adapter with editing disabled.
- Compare the rewritten first clean prediction against a full restart with
  the revised action on the same inputs.
- Trace solver indices and visible action IDs. For repeated updates, check
  that a later action is consumed only after its receipt event.
- For a sub-chunk edit, verify the editable latent range and the corresponding
  decoded frames. Score the response and report the detection status using the
  [evaluation protocol](evaluation.md).
