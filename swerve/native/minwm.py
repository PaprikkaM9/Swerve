"""Native minwm sampler paths for Swerve and training-free comparisons."""
import argparse
import fcntl
import os
import random
import statistics
import time
from . import assets
from .common import OUT, METHODS, save_rgb, read, write, events, development_group
from .timing_environment import POLICY, snapshot

USE_CAUSAL_CACHE = False



def make_task(group,event=None):
    n=group['num_latent_frames'] if event is None else event+8
    e=4 if event is None else event
    mapping=group['stale_commands_by_event']
    stale=mapping.get(str(e),mapping.get(e,group['requested_commands']))
    return dict(prompt=group['prompt'],seed=group['seed'],chunk_size=4,denoising_steps=4,
        receipt_step=2,intra_chunk_offset=0,event_pose_index=e,
        num_latent_frames=n,release_num_latent_frames=group['num_latent_frames'],
        stale_commands=stale[:n-1],requested_commands=group['requested_commands'][:n-1],
        wait_commands=stale[:n-1])


def canonical_rollout(base,task,noise):
    import torch
    base.reset(task,noise.initial)
    output=torch.zeros_like(noise.initial)
    for start in range(0,task['num_latent_frames'],4):
        active=noise.initial[:,start:start+4].clone()
        for step in range(4):
            clean=base.predict(active,step,start,'new')
            if step<3:active=base.add_noise(clean,noise.transitions[start//4][step],step+1)
        output[:,start:start+4]=clean
        base.commit(clean,start,'new')
    return output


def execute(base,noise,canonical,group,case,method,save_pixels):
    import torch
    from .conditioning import commands_to_viewmats

    e=case['event']; task=make_task(group,e)
    base.reset(task,noise.initial)
    output=canonical[:,:e+8].clone()
    for start in range(0,e,4):base.commit(output[:,start:start+4],start,'old')
    initial=noise.initial[:,e:e+4];bank=noise.transitions[e//4]
    active=initial.clone();states=[];cleans=[]
    for step in range(2):
        states.append(active)
        clean=base.predict(active,step,e,'old');cleans.append(clean)
        active=base.add_noise(clean,bank[step],step+1)
    if USE_CAUSAL_CACHE:
        from .cached_decoder import CachedDecoder
        decoder = CachedDecoder('minwm',base,base.decode)
        decoder.prepare(output[:,:e],case['case_id'])
        decode = decoder.decode
    else:
        decode = base.decode
    base.synchronize();request=time.perf_counter()
    for name,key in [('new','requested_commands'),('wait','wait_commands')]:
        base.views[name]=torch.from_numpy(commands_to_viewmats(task[key])).unsqueeze(0).to(base.device,base.dtype)
    calls=[]
    cond='old' if method=='wait' else 'new'
    first={'full_rollback':0,'wait':2,'swap':2,'partial_rollback':1,'swerve':3,
           'rewrite_only':2,'rewrite_reallocate':3,'renoising':2}[method]
    if method=='full_rollback':active=initial.clone()
    elif method=='partial_rollback':active=states[1]
    elif method=='renoising':
        from .renoising_noise import event_noise
        active=base.add_noise(cleans[-1],event_noise(initial,group,case),first)
    elif method in ['swerve','rewrite_only','rewrite_reallocate']:
        anchor=base.predict(initial,0,e,'new');calls.append(1)
        retain=.5 if method=='swerve' else 0.
        proxy=(anchor.float()+retain*(cleans[-1].float()-cleans[0].float())).to(initial.dtype)
        active=base.add_noise(proxy,bank[first-1],first)
    for step in range(first,4):
        clean=base.predict(active,step,e,cond);calls.append(step+1)
        if step<3:active=base.add_noise(clean,bank[step],step+1)
    output[:,e:e+4]=clean
    base.synchronize();current_latent=(time.perf_counter()-request)*1000
    current=decode(output[:,:e+4]).cpu().float()
    base.synchronize();current_ready=(time.perf_counter()-request)*1000
    base.commit(clean,e,cond)
    next_cond='wait' if method=='wait' else 'new'
    active=noise.initial[:,e+4:e+8].clone()
    for step in range(4):
        following=base.predict(active,step,e+4,next_cond)
        if step<3:active=base.add_noise(following,noise.transitions[e//4+1][step],step+1)
    output[:,e+4:e+8]=following
    base.synchronize();following_latent=(time.perf_counter()-request)*1000
    continuation=decode(output).cpu().float()
    base.synchronize();following_ready=(time.perf_counter()-request)*1000
    assert calls=={'full_rollback':[1,2,3,4],'wait':[3,4],'swap':[3,4],
        'partial_rollback':[2,3,4],'swerve':[1,4],
        'rewrite_only':[1,3,4],'rewrite_reallocate':[1,4],'renoising':[3,4]}[method]
    result=dict(current_latent_ready_ms=current_latent,current_pixels_ready_ms=current_ready,
        following_latent_ready_ms=following_latent,following_pixels_ready_ms=following_ready,
        active_steps_1based=calls,following_steps_1based=[1,2,3,4],request_monotonic_seconds=request,
        decoder_mode='native_causal_cache_per_chunk' if USE_CAUSAL_CACHE else 'original/full_available_prefix',pixel_endpoint='CPU float RGB',fps=16,
        semantic_response_verified=False,
        evaluation_semantics='Independent matched event from common Full history')
    if method=='renoising':
        from .renoising_noise import metadata
        result['renoising']=metadata(group,case)
    if save_pixels:
        f0,f1,f2=[base.pixel_boundary(v) for v in [e,e+4,e+8]];origin=max(0,f0-32)
        delivered=torch.cat([current[:,:f1],continuation[:,f1:f2]],dim=1)
        pixels=(delivered[0,origin:f2]*255).round().clamp(0,255).to(torch.uint8).contiguous()
        result.update(pixel_origin=origin,frame_ranges=dict(active=[f0-origin,f1-origin],
            following=[f1-origin,f2-origin],joint=[f0-origin,f2-origin]),
            global_frame_ranges=dict(active=[f0,f1],following=[f1,f2]),
            later_prefix_redecode_max_abs=float((current-continuation[:,:f1]).abs().max()))
        return result,pixels,output[:,e:e+8].cpu()
    return result,None,None


def native_noise_rng(group,noise):
    import torch
    torch.manual_seed(group['seed'])
    initial=torch.randn(noise.initial.shape,device=noise.initial.device,dtype=noise.initial.dtype)
    assert torch.equal(initial,noise.initial),'Native/default initial-noise RNG differs'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['smoke','generation','timing'],required=True)
    args=parser.parse_args()
    timing_io=None
    if args.phase=='timing':
        timing_io=(OUT/'evaluation_io.lock').open('a')
        fcntl.flock(timing_io,fcntl.LOCK_SH)
    import torch
    from .minwm_backend import MinWMBackend
    from .minwm_backend import make_noise_plan

    torch.set_num_threads(4);torch.set_grad_enabled(False);torch.cuda.set_device(0)
    root=assets.MINWM_SOURCE
    base=MinWMBackend(root,assets.MINWM_CHECKPOINT,
        root/'Wan21/configs/causal_forcing_dmd_camera.yaml',attention='sdpa')
    write(OUT/'runtime.json',dict(**base.metadata(),fps=16))
    groups=read(OUT/'manifest.json')['groups']
    if args.phase=='smoke':groups=[development_group()]
    if args.phase=='timing':groups=[development_group()]+groups
    for group in groups:
        cases=list(events(group));development=group['evaluation_split']=='development'
        filename='timing.json' if args.phase=='timing' else 'generation.json'
        if not development and all((OUT/'cases'/c['case_id']/m/filename).exists() for c in cases for m in METHODS):continue
        task=make_task(group);noise=make_noise_plan(base,task)
        context_path=OUT/'contexts'/f"{group['group_id']}.pt"
        if context_path.exists() and args.phase!='smoke':
            canonical=torch.load(context_path,map_location='cpu',weights_only=True).to(base.device,base.dtype)
        else:
            canonical=canonical_rollout(base,task,noise)
            context_path.parent.mkdir(parents=True,exist_ok=True);torch.save(canonical.cpu(),context_path)
        if args.phase=='smoke':
            # Exact original pipeline replay on the same training-only fixture.
            native_noise_rng(group,noise)
            native_video,native=base.pipeline.inference(noise=noise.initial.clone(),text_prompts=[group['prompt']],
                return_latents=True,profile=False,low_memory=True,viewmats=base.views['new'],Ks=base.intrinsics)
            error=float((native-canonical).float().abs().max())
            if error!=0:raise RuntimeError(f'Canonical/native minWM mismatch max_abs={error}')
        for case in cases:
            if args.phase=='timing' and not development and all(
                (OUT/'cases'/case['case_id']/method/'timing.json').exists() for method in METHODS):
                continue
            repeats=5 if args.phase=='timing' and not development else 1
            samples={m:[] for m in METHODS}
            for repeat in range(repeats):
                timing_environment=snapshot(0) if args.phase=='timing' else None
                order=METHODS.copy()
                if args.phase=='timing':random.Random(group['seed']+case['event']+repeat).shuffle(order)
                for method in order:
                    directory=OUT/'cases'/case['case_id']/method
                    if args.phase=='timing' and not development and (directory/'timing.json').exists():continue
                    if args.phase!='timing' and not development and (directory/'generation.json').exists():continue
                    print('RUN',args.phase,case['case_id'],method,repeat+1,flush=True)
                    result,pixels,active=execute(base,noise,canonical,group,case,method,args.phase!='timing')
                    if timing_environment is not None:result['timing_environment']=timing_environment
                    samples[method].append(result)
                    if args.phase!='timing':
                        if method=='full_rollback':
                            reference=canonical
                            if reference is not None:
                                error=float((active-reference[:,case['event']:case['event']+8].cpu()).float().abs().max())
                                result['native_parity_max_abs']=error
                                if args.phase=='smoke' and error!=0:raise RuntimeError(f'{method} native parity mismatch {error}')
                        directory.mkdir(parents=True,exist_ok=True)
                        save_rgb(directory,pixels);torch.save(active,directory/'active_and_following_latents.pt')
                        write(directory/'generation.json',dict(**result,case=case,method=method,formal_timing=False))
                    write(OUT/'progress.json',dict(state='running',phase=args.phase,latest=f"{case['case_id']}/{method}/r{repeat+1}",total_method_events=sum(len(g['event_pose_indices']) for g in groups)*len(METHODS)))
            if args.phase=='timing' and not development:
                for method in METHODS:
                    if not samples[method]:continue
                    median={k:statistics.median(v[k] for v in samples[method]) for k in [
                        'current_latent_ready_ms','current_pixels_ready_ms','following_latent_ready_ms','following_pixels_ready_ms']}
                    write(OUT/'cases'/case['case_id']/method/'timing.json',dict(samples=samples[method],median=median,repetitions=5,formal_timing=True,timing_policy=POLICY))
    write(OUT/('smoke_passed.json' if args.phase=='smoke' else f'{args.phase}_complete.json'),
        dict(status='completed',native_validation=args.phase=='smoke',formal_results=args.phase!='smoke'))
    if timing_io:timing_io.close()
