from .common import OUT, read

def motion(spec,method,tau=.5):
    import numpy as np
    from .pose import signed_rate,prehistory_scale
    root=OUT/'cases'/spec['case_id'];own=read(root/method/'pose.json');ref=read(root/'full_prefix_clamped/pose.json')
    row=dict(status='indeterminate',pose_status=own.get('status'),reference_pose_status=ref.get('status'),segments=[])
    if own.get('status')!='valid' or ref.get('status')!='valid':return row
    x=np.load(root/method/'poses.npz')['c2w'];y=np.load(root/'full_prefix_clamped/poses.npz')['c2w']
    bounds=spec.get('boundaries_latent',[spec.get('boundary_latent',1)])
    requests=spec['setting']=='second_interruption'
    actions=[spec['new_action']]
    if len(bounds)>1:actions.append(spec['third_action'] if requests else spec['old_action'])
    ends=[32+4*b for b in bounds[1:]]+[64]
    for boundary,hi,action in zip(bounds,ends,actions):
        lo=32+4*boundary;rates=signed_rate(x,action);reference=signed_rate(y,action)
        scale=1.
        if action in 'wsad':
            scale=prehistory_scale(x,y,32)
            if scale is None or not np.isfinite(scale) or scale<=0:
                row['segments'].append(dict(action=action,status='indeterminate_shared_history_translation_scale'));continue
            rates=rates*scale
        floor=.1*float(np.median(np.abs(reference[lo:hi])))
        usable=reference>max(floor,0);good=usable & (rates>=tau*reference) & (rates>0)
        ref_onset=next((i for i in range(lo,hi-1) if usable[i] and usable[i+1]),None)
        onset=next((i for i in range(lo,hi-1) if good[i] and good[i+1]),None)
        g=read(root/method/'generation.json');response=None
        if onset is not None:
            start,key=(32,'current_pixels_ready_ms') if onset<48 else (48,'following_pixels_ready_ms')
            response=g[key]+(onset-start)/24*1000
        row['segments'].append(dict(action=action,window=[lo,hi],reference_implements_command=ref_onset is not None,
            reference_onset_frame=ref_onset,first_response_frame=onset,
            status='indeterminate_reference_no_command_motion' if ref_onset is None else 'evaluated',
            window_no_response=ref_onset is not None and onset is None,first_response_ms=response,
            stale_frames=onset-lo if onset is not None else hi-lo,
            stale_is_lower_bound=onset is None,translation_scale=scale))
    row['status']='evaluated_with_segment_flags'
    if len(row['segments'])==2:
        a,b=row['segments'];on=a.get('first_response_frame');off=b.get('first_response_frame')
        refon=a.get('reference_onset_frame');refoff=b.get('reference_onset_frame');expected=4*(bounds[1]-bounds[0])
        row.update(requested_duration_frames=expected,observed_duration_frames=None if on is None or off is None else off-on,
            duration_error_frames=None if on is None or off is None else off-on-expected,
            duration_error_vs_reference_frames=None if any(v is None for v in [on,off,refon,refoff]) else (off-on)-(refoff-refon))
    return row
