"""Native HY frame-accurate updates with production short-press and five-evaluation schedules."""
import time


def evolve(initial,sigmas,predict,receive,spec,method,teacher=None,synchronize=lambda:None):
    """A current chunk only. predict(state, step, condition, phase) is native.

    Teacher trajectories are exclusive to the Full reference. The second
    request is registered by receive only upon reaching its actual state.
    """
    import torch
    from .hy_support import _euler_step
    if method=='full_prefix_clamped' and teacher is None:raise ValueError('Reference needs old teacher')
    if method!='full_prefix_clamped' and teacher is not None:raise ValueError('Fast arms cannot read teacher')
    repeated=spec['setting']=='second_interruption'
    receipts=[1,3] if repeated else [2]
    boundaries=spec.get('boundaries_latent',[spec.get('boundary_latent',1)])
    m=boundaries[0]
    x=initial.clone();states=[];cleans=[];flows=[];requests=[]
    def evaluate(state,k,tag,phase):
        v=predict(state,k,tag,phase)
        return v,state.float()-sigmas[k]*v.float()
    for k in range(receipts[0]):
        states.append(x.clone());v,c=evaluate(x,k,'old','prearrival');flows.append(v);cleans.append(c)
        x=_euler_step(x,v,sigmas,k)
    for index,receipt in enumerate(receipts):
        synchronize();stamp=time.perf_counter();tag=f'request{index+1}'
        receive(index)
        requests.append(dict(request=index+1,receipt_step=receipt,clock=stamp,
            state_sigma=float(sigmas[receipt]),condition=tag))
        stop=receipts[index+1] if index+1<len(receipts) else 4
        if index:m=boundaries[index]
        last_clean=cleans[-1].clone();last_state=states[-1]
        last_sigma=sigmas[receipt-1]
        epsilon=(last_state.float()-(1-last_sigma)*last_clean)/last_sigma
        # This branch is the only caller allowed access to teacher states/flows.
        if method=='full_prefix_clamped':
            reference=teacher
            if repeated and index==0:
                # Source for protecting the second request's first three latents
                # depends on A1 only, and is created before A2 is received.
                first_teacher=trajectory(initial,sigmas,predict,tag,'reference_A1_teacher',reference,m)
            x=initial.clone();start=0
        elif method in ['swap','wait']:
            if method=='wait' and spec['setting']!='single_boundary':
                raise ValueError('Wait control is currently defined for single-boundary requests only')
            start=receipt
        elif method=='renoising':
            start=receipt
            fresh=spec['renoising_noise'](index)
            x=((1-sigmas[start])*last_clean+sigmas[start]*fresh.float()).to(initial.dtype)
        elif method=='partial_rollback':
            start=receipt-1;x=states[start].clone()
        elif method=='swerve':
            anchor_flow,anchor=evaluate(initial,0,tag,'anchor')
            previous_anchor=cleans[0]
            proxy=anchor+0.5*(last_clean-previous_anchor)
            proxy[:,:,:m]=last_clean[:,:,:m]
            start=2 if repeated and index==0 else 3
            x=((1-sigmas[start])*proxy+sigmas[start]*epsilon).to(initial.dtype)
        else:raise ValueError(method)
        next_states=[];next_cleans=[];next_flows=[]
        if method=='swerve':
            next_states.append(initial.clone());next_cleans.append(anchor);next_flows.append(anchor_flow)
        for k in range(start,stop):
            next_states.append(x.clone())
            v,c=evaluate(x,k,'old' if method=='wait' else tag,'postarrival')
            if method=='full_prefix_clamped':
                v=v.clone();v[:,:,:m]=reference['flows'][k][:,:,:m]
            c=x.float()-sigmas[k]*v.float()
            next_cleans.append(c);next_flows.append(v)
            x=_euler_step(x,v,sigmas,k)
            x=x.clone()
            if method=='full_prefix_clamped':x[:,:,:m]=reference['states'][k+1][:,:,:m]
        # Maintain noise-level indexed cached evaluations for another request.
        if repeated and index==0:
            lookup={}
            if method=='swerve':lookup[0]=(initial.clone(),anchor,anchor_flow)
            offset=1 if method=='swerve' else 0
            for j,k in enumerate(range(start,stop)):
                lookup[k]=(next_states[j+offset],next_cleans[j+offset],next_flows[j+offset])
            # Swap retains the old first-step estimate as its initial reference;
            # Swerve and Full retain A1's evaluated first step.
            if 0 not in lookup:lookup[0]=(states[0],cleans[0],flows[0])
            states=[lookup.get(k,(None,None,None))[0] for k in range(stop)]
            cleans=[lookup.get(k,(None,None,None))[1] for k in range(stop)]
            flows=[lookup.get(k,(None,None,None))[2] for k in range(stop)]
            if method=='full_prefix_clamped':teacher=first_teacher
    assert bool(torch.isfinite(x).all())
    synchronize()
    return x,dict(requests=requests,last_request_clock=requests[-1]['clock'],
        first_request_clock=requests[0]['clock'],final_condition=f'request{len(receipts)}',
        prefix_policy='Full reference: per-step old-source flow/state clamp' if method=='full_prefix_clamped'
          else 'Native full Euler cleanup; Swerve masks the reentry clean proxy',
        repeated_policy='Native five-evaluation Swerve with ordered action arrival' if repeated and method=='swerve' else None)


def trajectory(initial,sigmas,predict,tag,phase,reference=None,prefix=0):
    from .hy_support import _euler_step
    x=initial.clone();states=[x.clone()];flows=[]
    for k in range(4):
        v=predict(x,k,tag,phase)
        if prefix:
            v=v.clone();v[:,:,:prefix]=reference['flows'][k][:,:,:prefix]
        flows.append(v.clone());x=_euler_step(x,v,sigmas,k)
        if prefix:x=x.clone();x[:,:,:prefix]=reference['states'][k+1][:,:,:prefix]
        states.append(x.clone())
    return dict(states=states,flows=flows)


def execute(pipeline,data,canonical,initial,group,case,method,save_pixels):
    import torch
    from . import common
    from .hy import condition, flow, decode, boundary
    from .cached_decoder import CachedDecoder
    from .hy_support import _build_context_caches,_scheduler_sigmas,_euler_step
    spec=group['pilot_spec'];e=case['event'];sigmas=_scheduler_sigmas(pipeline.scheduler,data['timesteps'])
    output=canonical[:,:,:e+8].clone();source=initial[:,:,e:e+4].clone()
    conditions={'old':condition(spec['stale_commands'],initial.device)};caches={};trace=[];visible=0
    selector=data.get('history_selector')
    if selector is None:
        from hyvideo.utils.retrieval_context import select_aligned_memory_frames
        selector=select_aligned_memory_frames
    def context(start,cond):
        return _build_context_caches(pipeline=pipeline,output=output,cond_latents=data['cond_latents'],
            start_frame=start,condition=cond,task_type=data['task_type'],timesteps=data['timesteps'],
            positive_text_cache=data['text_caches'][0],negative_text_cache=data['text_caches'][1],
            history_selector=selector)
    def predict(x,k,tag,phase):
        if tag.startswith('request'):assert int(tag[-1])<=visible,'Future request leaked'
        if tag not in caches:caches[tag]=context(e,conditions[tag])
        cache,selected=caches[tag]
        trace.append(dict(step_1based=k+1,condition=tag,phase=phase,visible_requests=visible,start_latent=e))
        return flow(pipeline,x,e,k,conditions[tag],cache,selected,data)
    def receive(index):
        nonlocal visible
        visible=index+1
        commands=(spec['requests'][index]['visible_requested_commands'] if spec['setting']=='second_interruption'
                  else spec['requested_commands'])
        conditions[f'request{visible}']=condition(commands,initial.device)
        trace.append(dict(kind='request_received',request=visible,receipt_step=(spec['requests'][index]['receipt_solver_step']
            if spec['setting']=='second_interruption' else spec['receipt_step'])))
    teacher=None
    if method=='full_prefix_clamped':teacher=trajectory(source,sigmas,predict,'old','reference_old_teacher')
    if method=='renoising':
        from .renoising_noise import event_noise
        spec=dict(spec,renoising_noise=lambda index:event_noise(source,dict(group,seed=int(group['seed'])+1000003*index),case))
    cache_decoder = CachedDecoder('hy',pipeline,lambda video: decode(pipeline,video))
    cache_decoder.prepare(output[:,:,:e],case['case_id'])
    active,info=evolve(source,sigmas,predict,receive,spec,method,teacher,torch.cuda.synchronize)
    output[:,:,e:e+4]=active;request=info['last_request_clock'];caches.clear()
    latent_ms=(time.perf_counter()-request)*1000
    current=cache_decoder.decode(output[:,:,:e+4]);torch.cuda.synchronize();current_ms=(time.perf_counter()-request)*1000
    final=conditions[info['final_condition']];cache,selected=context(e+4,final)
    following=initial[:,:,e+4:e+8].clone()
    for k in range(4):
        trace.append(dict(step_1based=k+1,condition=info['final_condition'],phase='following',visible_requests=visible,start_latent=e+4))
        v=flow(pipeline,following,e+4,k,final,cache,selected,data);following=_euler_step(following,v,sigmas,k)
    output[:,:,e+4:e+8]=following;cache=None
    torch.cuda.synchronize();following_latent=(time.perf_counter()-request)*1000
    continuation=cache_decoder.decode(output);torch.cuda.synchronize();following_ms=(time.perf_counter()-request)*1000
    # Replay error is measured only by the dedicated smoke run. The same
    # development input also warms timing, where no replay measurement exists.
    if spec.get('identity_check') and method=='full_prefix_clamped' and 'native_replay_error' in data:
        error=float((output[:,:,e:e+8].float()-canonical[:,:,e:e+8].float()).abs().max())
        assert error<=data['native_replay_error'],f'Pilot native identity mismatch {error}'
    f0,f1,f2=map(boundary,[e,e+4,e+8]);origin=f0-32
    pixels=torch.cat([current[:,:,:f1],continuation[:,:,f1:f2]],dim=2)
    pixels=(pixels[0,:,origin:f2]*255).clamp(0,255).to(torch.uint8).permute(1,0,2,3).contiguous()
    if teacher is not None and save_pixels:
        old=canonical[:,:,:e+4].clone();old[:,:,e:e+4]=teacher['states'][-1]
        source_rgb=decode(pipeline,old)
        source_pixels=(source_rgb[0,:,origin:f1]*255).clamp(0,255).to(torch.uint8).permute(1,0,2,3).contiguous()
        folder=common.OUT/'cases'/case['case_id']/'old_source';common.save_rgb(folder,source_pixels)
        common.write(folder/'generation.json',dict(reference='Privileged old-only source, never supplied to fast arms',formal_results=False))
    counts={p:sum(t.get('phase')==p for t in trace) for p in ['prearrival','anchor','postarrival','reference_old_teacher','reference_A1_teacher','following']}
    # The shared HY writer owns case/method/formal_timing. Keep those keys out
    # of this payload so its dict(**result, case=..., ...) call stays valid.
    result=dict(protocol_revision='hy_temporal_native_cleanup_v2_20261026',setting=spec['setting'],current_latent_ready_ms=latent_ms,
        current_pixels_ready_ms=current_ms,following_latent_ready_ms=following_latent,
        following_pixels_ready_ms=following_ms,request_monotonic_seconds=request,
        first_request_to_current_pixels_ms=(info['last_request_clock']-info['first_request_clock'])*1000+current_ms,
        fps=24,pixel_origin=origin,frame_ranges=dict(active=[32,48],following=[48,64],joint=[32,64]),
        global_frame_ranges=dict(active=[f0,f1],following=[f1,f2]),native_call_counts=counts,trace=trace,
        prefix_policy=info['prefix_policy'],repeated_policy=info['repeated_policy'],requests=info['requests'],
        decoder='HY native causal VAE per-chunk cache -> CPU float RGB',diagnostic_timing_formal=False,
        timing_scope='Single exploratory execution; includes actual teacher calls after receipt, no five-repeat timing.',
        semantic_response_verified=False,no_pixels_delivered_before_second_request=True if visible==2 else None)
    if method=='renoising':
        from .renoising_noise import metadata
        result['renoising']=dict(metadata(group,case), request_noise_seeds=[metadata(dict(group,seed=int(group['seed'])+1000003*i),case)['seed'] for i in range(visible)])
    if method=='swerve' and spec['setting']=='second_interruption':
        assert sum(counts[key] for key in ['prearrival','anchor','postarrival']) == 5
    return result,pixels,output[:,:,e:e+8].detach().cpu()


def install(native, groups):
    from .common import ROOT, INPUTS, read
    native.execute = execute
    native.fixture_key = lambda g: f"p{g['prompt_index']}-{g['pilot_spec']['old_action']}-seed{g['seed']}"
    warmup = read(INPUTS/'protocols/hy_temporal_development.json')['groups'][0]
    warmup['reference_image'] = str(ROOT / warmup['reference_image'])
    warmup['pilot_spec']['reference_image'] = warmup['reference_image']
    warmup['methods'] = native.METHODS
    native.smoke_group = lambda: warmup
