"""Native hy sampler paths for Swerve and training-free comparisons."""
import argparse
import fcntl
import gc
import os
import random
import statistics
import sys
import time
from copy import deepcopy
from types import SimpleNamespace
from . import assets
from .common import OUT, METHODS, TOTAL, GPU_INDEX, save_rgb, read, write, events, development_group
from .timing_environment import POLICY, snapshot

sys.path.insert(0,str(assets.HY_SOURCE))
USE_CAUSAL_CACHE = False


def boundary(latent):
    return 0 if latent == 0 else 4*latent-3


def condition(commands, device):
    from .hy_support import condition_from_commands
    from .hy_support import _condition_to_device
    return _condition_to_device(condition_from_commands(commands),device)


def flow(pipeline, active, start, step, cond, caches, selected, data):
    """Native model arguments, with no diagnostic per-forward synchronization."""
    import torch
    from .hy_support import _autocast_context
    t=data['timesteps'][step]
    hidden=torch.cat([active,data['cond_latents'][:,:,start:start+4]],dim=1)
    hidden=pipeline.scheduler.scale_model_input(hidden,t)
    def call(cache):
        return pipeline.transformer(bi_inference=False,ar_txt_inference=False,ar_vision_inference=True,
            hidden_states=hidden,timestep=torch.full((4,),t,device=active.device,dtype=t.dtype),
            timestep_r=None,mask_type=data['task_type'],return_dict=False,
            viewmats=cond.viewmats[:,start:start+4].to(pipeline.target_dtype),
            Ks=cond.intrinsics[:,start:start+4].to(pipeline.target_dtype),
            action=cond.actions[:,start:start+4].to(pipeline.target_dtype),kv_cache=cache,
            cache_vision=False,rope_temporal_size=4+len(selected),start_rope_start_idx=len(selected))[0]
    with _autocast_context(pipeline,active.device):
        positive=call(caches[0])
        if pipeline.do_classifier_free_guidance:
            negative=call(caches[1])
            return negative+pipeline.guidance_scale*(positive-negative)
        return positive


def decode(pipeline, latents):
    """Identical scaling, native VAE decode and CPU-float RGB conversion."""
    import torch
    from hyvideo.commons import auto_offload_model
    scaled=latents/pipeline.vae.config.scaling_factor
    if getattr(pipeline.vae.config,'shift_factor',None):
        scaled=scaled+pipeline.vae.config.shift_factor
    with torch.autocast(device_type='cuda',dtype=pipeline.vae_dtype,enabled=pipeline.vae_autocast_enabled), \
         auto_offload_model(pipeline.vae,pipeline.execution_device,enabled=pipeline.enable_offloading):
        video=pipeline.vae.decode(scaled,return_dict=False,generator=None)[0]
    return (video/2+0.5).clamp(0,1).cpu().float()


def execute(pipeline, data, canonical, initial, group, case, method, save_pixels):
    import torch
    from .hy_support import _build_context_caches, _euler_step, _scheduler_sigmas
    select_aligned_memory_frames=data.get('history_selector')
    if select_aligned_memory_frames is None:
        from hyvideo.utils.retrieval_context import select_aligned_memory_frames

    e=case['event']; r=2
    torch.cuda.reset_peak_memory_stats() if initial.is_cuda else None
    sigmas=_scheduler_sigmas(pipeline.scheduler,data['timesteps'])
    output=initial.clone()
    output[:,:,:e]=canonical[:,:,:e]
    mapping=group['stale_commands_by_event']
    stale_commands=mapping.get(str(e),mapping.get(e))
    stale=condition(stale_commands,initial.device)
    def context(start,cond):
        return _build_context_caches(pipeline=pipeline,output=output,cond_latents=data['cond_latents'],
            start_frame=start,condition=cond,task_type=data['task_type'],timesteps=data['timesteps'],
            positive_text_cache=data['text_caches'][0],negative_text_cache=data['text_caches'][1],
            history_selector=select_aligned_memory_frames)
    old_cache, old_selected=context(e,stale)
    active=initial[:,:,e:e+4].clone()
    states=[]; cleans=[]
    for step in range(r):
        states.append(active.clone())
        prediction=flow(pipeline,active,e,step,stale,old_cache,old_selected,data)
        cleans.append(active.float()-sigmas[step]*prediction.float())
        active=_euler_step(active,prediction,sigmas,step)
    if USE_CAUSAL_CACHE:
        from .cached_decoder import CachedDecoder
        decoder = CachedDecoder('hy',pipeline,lambda latents: decode(pipeline,latents))
        decoder.prepare(output[:,:,:e],case['case_id'])
        decode_chunk = decoder.decode
    else:
        decode_chunk = lambda latents: decode(pipeline,latents)
    torch.cuda.synchronize()
    request=time.perf_counter()
    # New command preparation and device transfer are inside the arrival clock.
    requested=condition(group['requested_commands'],initial.device)
    calls=[]
    if method=='wait':
        caches,selected=old_cache,old_selected
        current_cond=stale
        first=2
    else:
        # Stale history K/V is dead after the prearrival steps for every
        # immediate-switch method. Keeping both full 20-frame caches doubles
        # memory at long-history events without changing the computation.
        old_cache=None
        caches,selected=context(e,requested)
        current_cond=requested
        first={'full_rollback':0,'swap':2,'partial_rollback':1,'swerve':3,
               'rewrite_only':2,'rewrite_reallocate':3,'renoising':2}[method]
        if method=='full_rollback': active=initial[:,:,e:e+4].clone()
        if method=='partial_rollback': active=states[1]
        if method=='renoising':
            from .renoising_noise import event_noise
            epsilon=event_noise(initial[:,:,e:e+4],group,case)
            active=((1-sigmas[first])*cleans[-1].float()+sigmas[first]*epsilon.float()).to(initial.dtype)
        if method in ['swerve','rewrite_only','rewrite_reallocate']:
            prediction=flow(pipeline,initial[:,:,e:e+4],e,0,requested,caches,selected,data)
            anchor=initial[:,:,e:e+4].float()-sigmas[0]*prediction.float()
            retain=0.5 if method=='swerve' else 0.0
            refinement=cleans[-1].float()-cleans[0].float()
            retained=retain*refinement
            proxy=anchor+retained
            if method=='swerve' and data.get('capture_refinement') is not None:
                data['capture_refinement'](refinement,retained,retain)
            epsilon=(states[-1].float()-(1-sigmas[1])*cleans[-1].float())/sigmas[1]
            active=((1-sigmas[first])*proxy+sigmas[first]*epsilon).to(initial.dtype)
            calls.append(1)
    for step in range(first,4):
        prediction=flow(pipeline,active,e,step,current_cond,caches,selected,data)
        active=_euler_step(active,prediction,sigmas,step)
        calls.append(step+1)
    output[:,:,e:e+4]=active
    # Current-chunk context is never used by the following chunk. Release it
    # before full-prefix native VAE decoding and the next context construction.
    caches=None
    old_cache=None
    torch.cuda.synchronize()
    latent_ready=(time.perf_counter()-request)*1000
    current=decode_chunk(output[:,:,:e+4])
    torch.cuda.synchronize()
    current_ready=(time.perf_counter()-request)*1000
    # Wait's new action starts relative to the pose reached after its stale chunk.
    next_cond=stale if method=='wait' else requested
    next_cache,next_selected=context(e+4,next_cond)
    following=initial[:,:,e+4:e+8].clone()
    for step in range(4):
        prediction=flow(pipeline,following,e+4,step,next_cond,next_cache,next_selected,data)
        following=_euler_step(following,prediction,sigmas,step)
    output[:,:,e+4:e+8]=following
    next_cache=None
    torch.cuda.synchronize()
    following_latent_ready=(time.perf_counter()-request)*1000
    continuation=decode_chunk(output[:,:,:e+8])
    torch.cuda.synchronize()
    following_ready=(time.perf_counter()-request)*1000
    assert calls=={'full_rollback':[1,2,3,4],'wait':[3,4],'swap':[3,4],
                   'partial_rollback':[2,3,4],'swerve':[1,4],
                   'rewrite_only':[1,3,4],'rewrite_reallocate':[1,4],'renoising':[3,4]}[method]
    result=dict(current_latent_ready_ms=latent_ready,current_pixels_ready_ms=current_ready,
                following_latent_ready_ms=following_latent_ready,following_pixels_ready_ms=following_ready,
                active_steps_1based=calls,following_steps_1based=[1,2,3,4],
                pixel_endpoint='native causal VAE cache -> CPU float RGB' if USE_CAUSAL_CACHE else 'native VAE full available prefix -> CPU float RGB',
                first_response_ms=None,semantic_response_verified=False,
                request_monotonic_seconds=request,arrival_simulated_after_native_steps=2,
                peak_cuda_memory_gib=torch.cuda.max_memory_allocated()/1024**3 if initial.is_cuda else None)
    if method=='renoising':
        from .renoising_noise import metadata
        result['renoising']=metadata(group,case)
    if data.get('post_delivery_callback') is not None:
        result.update(data['post_delivery_callback'](output,initial,context,requested,stale,request,result))
    if save_pixels:
        f0,f1,f2=map(boundary,[e,e+4,e+8]); origin=max(0,f0-32)
        # Preserve the RGB delivered at each endpoint; don't replace current
        # frames retrospectively with a future longer-prefix decode.
        delivered=torch.cat([current[:,:,:f1],continuation[:,:,f1:f2]],dim=2)
        result.update(pixel_origin=origin,frame_ranges=dict(active=[f0-origin,f1-origin],
                       following=[f1-origin,f2-origin],joint=[f0-origin,f2-origin]),
                       global_frame_ranges=dict(active=[f0,f1],following=[f1,f2]),fps=24,
                       later_prefix_redecode_max_abs=float((current-continuation[:,:,:f1]).abs().max()))
        pixels=(delivered[0,:,origin:f2]*255).clamp(0,255).to(torch.uint8).permute(1,0,2,3).contiguous()
        return result,pixels,output[:,:,e:e+8].detach().cpu()
    return result,None,None


def smoke_group():
    return development_group()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['smoke','generation','timing'],required=True)
    parser.add_argument('--limit-groups',type=int)
    args=parser.parse_args()
    timing_io=None
    if args.phase=='timing':
        timing_io=(OUT/'evaluation_io.lock').open('a')
        fcntl.flock(timing_io,fcntl.LOCK_SH)
    import torch
    from hyvideo.commons.parallel_states import initialize_parallel_state
    from hyvideo.commons.infer_state import initialize_infer_state
    from hyvideo.commons import auto_offload_model
    from hyvideo.pipelines.worldplay_video_pipeline import HunyuanVideo_1_5_Pipeline
    from .hy_support import _initialize_text_caches

    torch.set_num_threads(4); torch.set_grad_enabled(False); torch.cuda.set_device(0)
    initialize_parallel_state(sp=1)
    initialize_infer_state(SimpleNamespace(sage_blocks_range='0-0',use_sageattn=False,
        enable_torch_compile=False,use_fp8_gemm=False,quant_type='fp8-per-block',
        include_patterns='double_blocks',use_vae_parallel=False))
    pipeline=HunyuanVideo_1_5_Pipeline.create_pipeline(
        pretrained_model_name_or_path=str(assets.HY_BASE),
        transformer_version='480p_i2v',create_sr_pipeline=False,force_sparse_attn=False,
        transformer_dtype=torch.bfloat16,enable_offloading=True,enable_group_offloading=False,
        action_ckpt=str(assets.HY_ACTION))
    pipeline.transformer.set_attn_mode('torch'); pipeline.transformer.config.attn_mode='torch'
    if globals().get('configure_pipeline') is not None:
        configure_pipeline(pipeline)
    runtime=dict(device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
        torch=torch.__version__,transformer_dtype=str(next(pipeline.transformer.parameters()).dtype),
        vae_dtype=str(next(pipeline.vae.parameters()).dtype),attention='torch SDPA',
        native_source_revision='1588e1336e842b03b0a7860c654ebd7c46bb065e')
    runtime.update(globals().get('RUNTIME_EXTRA',{}));write(OUT/'runtime.json',runtime)
    groups=[smoke_group()] if args.phase=='smoke' else read(OUT/'manifest.json')['groups']
    if args.phase=='timing': groups=[smoke_group()]+groups
    if args.limit_groups: groups=groups[:args.limit_groups]
    original=pipeline.ar_rollout
    total=0
    for group in groups:
        methods=group.get('methods',METHODS)
        if not methods or not set(methods)<=set(METHODS):
            raise ValueError('Invalid per-group method selection')
        cases=list(events(group))
        phase_file='timing.json' if args.phase=='timing' else 'generation.json'
        if group['evaluation_split']!='development' and all((OUT/'cases'/c['case_id']/m/phase_file).exists() for c in cases for m in methods):
            continue
        def wrapped(**data):
            nonlocal total
            initial=data['latents'].clone()
            fixture_key=globals().get('fixture_key',lambda g:g['group_id'])(group)
            fixture_path=OUT/'contexts'/f"{fixture_key}.pt"
            native_replay_error=0.0
            if args.phase!='smoke' and fixture_path.exists():
                fixture=torch.load(fixture_path,map_location='cpu',weights_only=True)
                assert torch.equal(initial.cpu(),fixture['initial']), 'Native seed/noise changed between quality and timing'
                canonical=fixture['canonical'].to(initial.device)
            else:
                scheduler_initial=deepcopy(pipeline.scheduler) if args.phase=='smoke' else None
                canonical=original(**dict(data,latents=initial.clone())).detach().clone()
                if args.phase=='smoke':
                    # Native AR leaves the scheduler at its final step. Replay
                    # from the exact initial scheduler, not the consumed state.
                    pipeline.scheduler=deepcopy(scheduler_initial)
                    replay=original(**dict(data,latents=initial.clone()))
                    native_replay_error=float((canonical.float()-replay.float()).abs().max())
                fixture_path.parent.mkdir(parents=True,exist_ok=True)
                torch.save(dict(initial=initial.cpu(),canonical=canonical.cpu()),fixture_path)
            with auto_offload_model(pipeline.transformer,pipeline.execution_device,enabled=True):
                data['text_caches']=_initialize_text_caches(pipeline=pipeline,
                    prompt_embeds=data['prompt_embeds'],prompt_mask=data['prompt_mask'],vision_states=data['vision_states'],
                    task_type=data['task_type'],extra_kwargs=data['extra_kwargs'],device=initial.device)
                for case in cases:
                    # A development-only event warms every method, outside measured repetitions.
                    repetitions=1 if args.phase!='timing' or group['evaluation_split']=='development' else 5
                    samples={m:[] for m in methods}
                    for repeat in range(repetitions):
                        timing_environment=snapshot(GPU_INDEX) if args.phase=='timing' else None
                        order=list(methods)
                        # Full is first for smoke parity; formal timing order rotates deterministically.
                        if args.phase=='timing':
                            random.Random(group['seed']+case['event']+repeat).shuffle(order)
                        for method in order:
                            directory=OUT/'cases'/case['case_id']/method
                            if args.phase=='timing' and group['evaluation_split']!='development' and (directory/'timing.json').exists():
                                continue
                            if args.phase!='timing' and (directory/'generation.json').exists() and args.phase!='smoke':
                                continue
                            print('RUN',args.phase,case['case_id'],method,repeat+1,flush=True)
                            if args.phase=='smoke':data['native_replay_error']=native_replay_error
                            result,pixels,active=execute(pipeline,data,canonical,initial,group,case,method,args.phase!='timing')
                            if timing_environment is not None:result['timing_environment']=timing_environment
                            samples[method].append(result)
                            if args.phase!='timing':
                                if method=='full_rollback':
                                    error=float((active.float()-canonical[:,:,case['event']:case['event']+8].float().cpu()).abs().max())
                                    result['native_full_parity_max_abs']=error
                                    if args.phase=='smoke' and error>native_replay_error:
                                        raise RuntimeError(f'Full adapter/native mismatch {error} exceeds measured native replay error {native_replay_error}')
                                directory.mkdir(parents=True,exist_ok=True)
                                if globals().get('COMPRESS_RGB',False):save_rgb(directory,pixels)
                                else:torch.save(pixels,directory/'pixels.pt')
                                torch.save(active,directory/'active_and_following_latents.pt')
                                write(directory/'generation.json',dict(**result,case=case,method=method,
                                    formal_timing=False,scope='Quality collection; timings diagnostic only'))
                            total+=1
                            write(OUT/'progress.json',dict(state='running',phase=args.phase,latest=f"{case['case_id']}/{method}/r{repeat+1}",
                                completed_this_run=total,total_method_events=TOTAL,total_timing_repetitions=TOTAL*5))
                    if args.phase=='timing' and group['evaluation_split']!='development':
                        for method in methods:
                            if not samples[method]:continue
                            median={key:statistics.median(v[key] for v in samples[method]) for key in [
                                'current_latent_ready_ms','current_pixels_ready_ms','following_latent_ready_ms','following_pixels_ready_ms']}
                            write(OUT/'cases'/case['case_id']/method/'timing.json',dict(samples=samples[method],median=median,
                                repetitions=5,formal_timing=True,exclusive_both_gpu_work_locks=False,timing_policy=POLICY))
            return canonical
        pipeline.ar_rollout=wrapped
        cond=condition(group['requested_commands'],torch.device('cpu'))
        pipeline(prompt=group['prompt'],negative_prompt='',reference_image=group['reference_image'],
            aspect_ratio='832:480',num_inference_steps=4,video_length=(group['num_latent_frames']-1)*4+1,
            seed=group['seed'],output_type='latent',prompt_rewrite=False,return_pre_sr_video=False,
            viewmats=cond.viewmats,Ks=cond.intrinsics,action=cond.actions,few_step=True,chunk_latent_frames=4,
            model_type='ar',user_height=480,user_width=832,enable_sr=False,transformer_resident_ar_rollout=True,
            **globals().get('PIPELINE_EXTRA_KWARGS',{}))
        pipeline.ar_rollout=original
        gc.collect(); torch.cuda.empty_cache()
    if globals().get('after_generation') is not None:
        after_generation(args.phase)
    if args.phase=='smoke':
        write(OUT/'smoke_passed.json',dict(status='passed',prompt_index=0,dataset_split='train',
            native_replay_checked=True,full_native_parity_within_native_replay_error=True,
            schedules_verified=True,lossless_pixels=True,formal_results=False))
    else:
        suffix='partial' if args.limit_groups else 'complete'
        write(OUT/f'{args.phase}_{suffix}.json',dict(status=suffix,new_runs=total,limited_groups=args.limit_groups))
    if timing_io:timing_io.close()
