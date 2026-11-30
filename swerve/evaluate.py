"""Score local runs and retain detection, censoring, and geometry flags."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

from .native import common
from .run import configure


def required(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return common.read(path)


def cases(groups):
    for group in groups:
        for event in common.events(group):
            path = common.OUT/'cases'/event['case_id']
            for method in group['methods']:
                yield group, event, method, path/method


def pose_errors(group, event, directory, gen):
    """ViPE errors relative to the requested command trajectory (appendix D)."""
    import numpy as np
    from .native.conditioning import commands_to_viewmats

    if common.read(directory/'pose.json').get('status') != 'valid':
        return dict(R_dist_rad=None,T_dist=None)
    spec = group.get('pilot_spec')
    commands = spec['requested_commands'] if spec and spec['setting'] == 'single_boundary' else group['requested_commands']
    if spec and spec['setting'] != 'single_boundary':
        return dict(R_dist_rad=None,T_dist=None)
    with np.load(directory/'poses.npz') as saved:
        estimated = saved['c2w'].astype(np.float64)
    target = np.linalg.inv(commands_to_viewmats(commands).astype(np.float64))
    origin = gen['pixel_origin']
    samples = np.arange(max(0,(origin+3)//4),min(len(target),(origin+len(estimated)+3)//4))
    start = event['event'] + (spec['boundary_latent'] if spec else 0)
    mask = (samples >= start) & (samples < event['event']+4)
    if not mask.any():
        return dict(R_dist_rad=None,T_dist=None)
    x, y = estimated[4*samples-origin], target[samples]
    x, y = np.linalg.inv(x[0]) @ x, np.linalg.inv(y[0]) @ y
    angle = np.arccos(np.clip((np.einsum('nij,nij->n',x[:,:3,:3],y[:,:3,:3])-1)/2,-1,1))
    a,b = x[:,:3,3], y[:,:3,3]
    norms = np.linalg.norm(b,axis=1)
    k = int(np.argmax(norms))
    den = np.linalg.norm(a[k])
    translation = float(((a[mask]*(norms[k]/den)-b[mask])**2).sum(axis=1).mean()) if min(den,norms[k])>1e-8 else None
    return dict(R_dist_rad=float(angle[mask].mean()),T_dist=translation)


def temporal_quality(groups):
    import lpips
    import torch
    from .native.score import consistency

    torch.set_num_threads(4)
    model = lpips.LPIPS(net='alex',verbose=False).eval().requires_grad_(False)
    for group, event, method, directory in cases(groups):
        if (directory/'quality.json').exists():
            continue
        gen = required(directory/'generation.json')
        reference = directory.parent/'full_prefix_clamped'
        specs = group['pilot_spec']
        first = specs.get('boundaries_latent',[specs.get('boundary_latent',1)])[0]
        last = specs['boundaries_latent'][-1] if specs['setting']=='second_interruption' else first
        active = event['event']
        start = 4*active-gen['pixel_origin']
        edge = start+4*first
        boundary = start+4*last
        limit = start+16
        x,y = common.load_rgb(directory),common.load_rgb(reference)
        u = x[boundary].float()-x[boundary-1].float()
        v = y[boundary].float()-y[boundary-1].float()
        z = torch.load(directory/'active_and_following_latents.pt',map_location='cpu',weights_only=True).float()
        zfull = torch.load(reference/'active_and_following_latents.pt',map_location='cpu',weights_only=True).float()
        dz, dr = z[:,:,last]-z[:,:,last-1], zfull[:,:,last]-zfull[:,:,last-1]
        with torch.inference_mode():
            q = {n:consistency(model,x[a:b],y[a:b]) for n,a,b in
                 [('prefix',start,edge),('suffix',edge,limit),('following',limit,min(len(x),limit+16))]}
        q['boundary_rgb_l1'] = float((u-v).abs().mean()/255)
        q['boundary_latent_nmse'] = float((dz-dr).square().mean()/dr.square().mean().clamp_min(1e-8))
        common.write(directory/'quality.json',q)


def response_temporal(groups):
    from .native.temporal_timing import formal_motion

    for group, _, method, directory in cases(groups):
        timing = required(directory/'timing.json')
        values = {str(tau):formal_motion(group['pilot_spec'],method,timing,tau) for tau in (0.3,0.5,0.7)}
        common.write(directory/'response.json',dict(values['0.5'],tau_sensitivity=values))


def median_scene(rows, key):
    values = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None and math.isfinite(value):
            values[row['scene']].append(value)
    return statistics.median(statistics.median(v) for v in values.values()) if values else None


def report(groups, temporal):
    rows = []
    for g,event,method,directory in cases(groups):
        gen = required(directory/'generation.json')
        quality = common.read(directory/'quality.json')
        vbench = common.read(directory/'vbench.json')
        timing = common.read(directory/'timing.json').get('median',{})
        response = common.read(directory/'response.json')
        timing_endpoint = 'following_pixels_ready_ms' if method=='wait' else 'current_pixels_ready_ms'
        row = dict(scene=g['scene_id'] if 'scene_id' in g else g['prompt_index'], case_id=event['case_id'],
                   method=method, setting=event.get('setting',g['evaluation_split']),
                   pixel_ms=timing.get(timing_endpoint),
                   lpips=quality.get('suffix' if temporal else 'active',{}).get('lpips'),
                   psnr_db=quality.get('suffix',{}).get('psnr_global_mse_db') if temporal else quality.get('active',{}).get('psnr_global_mse_db'),
                   prefix_lpips=quality.get('prefix',{}).get('lpips'),next_lpips=quality.get('following',{}).get('lpips'),
                   boundary_rgb_l1=quality.get('boundary_rgb_l1'),boundary_latent_nmse=quality.get('boundary_latent_nmse'),
                   vbench_pct=100*vbench['joint']['mean5'] if vbench.get('joint') else None)
        if temporal:
            segments = response.get('segments',[])
            selected = segments[-1] if segments else {}
            onset = selected.get('first_response_frame')
            short = event['setting']=='multiple_boundaries'
            detected = (len(segments)==2 and all(s.get('status')=='evaluated' and s.get('first_response_frame') is not None for s in segments)) if short else (selected.get('status')=='evaluated' and onset is not None)
            flags = [s.get('status') for s in segments]
            window_miss = any(s.get('window_no_response') is True for s in segments) if short else selected.get('window_no_response') is True
            first = response.get('first_response_ms') if not short and detected else None
        else:
            selected = response.get('tau_0.5',{})
            onset = selected.get('first_response_frame')
            flags = [response.get('status')]
            detected = response.get('status')=='evaluated' and onset is not None
            window_miss = selected.get('window_no_response') is True
            first = selected.get('first_response_ms') if detected else None
        rt = None
        if not temporal and detected:
            fps = gen['fps']
            lo,hi = gen['frame_ranges']['active']
            steps = len(gen['active_steps_1based'])
            scheduled_steps = 4-g['receipt_step']
            # Decode never moves the active chunk earlier than its playback slot.
            rt = (scheduled_steps+max(0,steps-scheduled_steps))/4*(hi-lo)/fps*1000 + (onset-lo)/fps*1000
        row.update(first_ms=first, rt_ms=rt, detected=detected, window_no_response=window_miss and not detected,
                   response_flags=flags, geometry=pose_errors(g,event,directory,gen))
        rows.append(row)

    groups_by_method = defaultdict(list)
    for row in rows:
        groups_by_method[row['setting'],row['method']].append(row)
    metrics = ['pixel_ms','first_ms','rt_ms','lpips','psnr_db','prefix_lpips','next_lpips','boundary_latent_nmse','boundary_rgb_l1','vbench_pct']
    summary = []
    for (setting,method), sel in groups_by_method.items():
        wait_by_event = {r['case_id']:r for r in groups_by_method.get((setting,'wait'),[])}
        values = {k:median_scene(sel,k) for k in metrics}
        wait_first = median_scene(list(wait_by_event.values()),'first_ms')
        # A missing response affects only the methods in this paired comparison.
        comparable = [dict(r,ratio=wait_by_event[r['case_id']]['first_ms']/r['first_ms']) for r in sel
                      if r['first_ms'] and r['case_id'] in wait_by_event and wait_by_event[r['case_id']]['first_ms'] is not None]
        summary.append(dict(setting=setting,method=method,scheduled=len(sel),confirmed=sum(r['detected'] for r in sel),
                            window_miss=sum(r['window_no_response'] for r in sel),
                            speedup=wait_first/values['first_ms'] if wait_first and values['first_ms'] else None,
                            paired_events=len(comparable),paired_speedup=median_scene(comparable,'ratio'),
                            detected_while_wait_missed=sum(r['detected'] and wait_by_event.get(r['case_id'],{}).get('window_no_response',False) for r in sel),
                            metrics=values))
    common.write(common.OUT/'evaluation.json',dict(rows=rows,summary=summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('stage', choices=['quality','vbench','pose','response','report'])
    args = p.parse_args()
    out = args.out.resolve()
    manifest = required(out/'manifest.json')
    groups = manifest['groups']
    temporal = manifest['protocol']=='temporal'
    configure(out,manifest['backbone'],groups)
    if args.stage=='report':
        report(groups,temporal)
    elif args.stage=='pose':
        from .native.pose import extract
        extract()
    elif args.stage=='response':
        if temporal:
            response_temporal(groups)
        else:
            from .native.pose import evaluate
            evaluate()
    elif temporal and args.stage=='quality':
        temporal_quality(groups)
    else:
        from .native import score
        sys.argv = [sys.argv[0],'--phase',args.stage]
        if temporal:
            score.REFERENCE = 'full_prefix_clamped'
        score.main()


if __name__ == '__main__':
    main()
