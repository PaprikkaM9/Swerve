"""Official ViPE extraction and prespecified signed-velocity response scoring."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from .common import OUT, METHODS, FPS, TOTAL, load_rgb, read, write, events, summarize

from .assets import VIPE_CACHE as WEIGHTS
os.environ.update(TORCH_HOME=str(WEIGHTS/'torch'),HF_HOME=str(WEIGHTS/'huggingface'),
                  HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',
                  MPLCONFIGDIR=str(WEIGHTS/'matplotlib'),XDG_CACHE_HOME=str(WEIGHTS/'xdg'))


@contextmanager
def observe_backend():
    """Read the optimized graph's residual; don't use ViPE's default export zero."""
    import torch
    from vipe.slam.components.factor_graph import FactorGraph
    original=FactorGraph.update_batch
    measurement={}
    def wrapped(graph,*args,**kwargs):
        result=original(graph,*args,**kwargs)
        with torch.no_grad():
            coordinates,valid=graph.buffer.reproject_dense_disp(graph.ii,graph.jj)
            target=graph.target[0]
            weights=graph.weight[0].clamp_min(0)
            height,width=target.shape[-3:-1]
            scale=torch.tensor([width,height],device=target.device,dtype=target.dtype)
            square=((coordinates-target)/scale).square()
            # Reprojection validity is a geometric mask, in addition to learned weights.
            if valid is not None:
                if valid.ndim==weights.ndim-1: valid=valid.unsqueeze(-1)
                weights=weights*valid.to(weights.dtype)
            denominator=weights.sum()
            rms=((square*weights).sum()/denominator).sqrt() if denominator>0 else torch.tensor(float('nan'))
            value=float(rms.cpu())
            import math
            measurement.update(normalized_weighted_rms=value if math.isfinite(value) else None,weight_sum=float(denominator.cpu()),
                definition='sqrt(sum(weight*valid*((reprojected-target)/[width,height])^2)/sum(weight*valid)); final optimized backend graph',
                measured=True)
        return result
    FactorGraph.update_batch=wrapped
    try: yield measurement
    finally: FactorGraph.update_batch=original


def extract(smoke=False):
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from vipe.config.parse import parse_untyped_config
    from vipe.pipeline import make_pipeline
    from vipe.streams.frame_dir_stream import FrameDirStream

    torch.set_num_threads(4);torch.set_grad_enabled(False)
    cfg=parse_untyped_config('default',hydra_args=['pipeline=default'])
    cfg.pipeline.init.instance=None;cfg.pipeline.post.depth_align_model=None
    cfg.pipeline.output.save_viz=False;cfg.pipeline.output.save_artifacts=False
    cfg.pipeline.output.path=str(OUT/'unused_dense_exports');cfg.pipeline.slam.buffer=128
    write(OUT/'pose_config.json',OmegaConf.to_container(cfg.pipeline,resolve=True))
    pipeline=make_pipeline(cfg.pipeline);pipeline.return_payload=True
    done=0
    if smoke:
        from .common import development_group
        groups=[development_group()]
    else:
        groups=read(OUT/'manifest.json')['groups']
    for group in groups:
        for case in events(group):
            for method in (['full_rollback'] if smoke else group.get('methods',METHODS)):
                directory=OUT/'cases'/case['case_id']/method
                if (directory/'pose.json').exists(): done+=1;continue
                if not (directory/'generation.json').exists():continue
                pixels=load_rgb(directory)
                temporary=OUT/'pose-input'/case['case_id']/method
                temporary.mkdir(parents=True,exist_ok=True)
                from .storage_space import wait_for_space
                wait_for_space(pixels.numel()+64*1024**2,f'ViPE temporary PNG:{temporary}',disk_path=temporary)
                row=dict(method=method,case=case,fps=FPS,source='lossless native RGB; preceding 32 shared frames plus two delivered chunks')
                try:
                    for i,image in enumerate(pixels.permute(0,2,3,1).numpy()):
                        Image.fromarray(image).save(temporary/f'{i:06d}.png')
                    stream=FrameDirStream(temporary,seek_range=range(len(pixels)));stream._fps=float(FPS)
                    with observe_backend() as measurement:
                        payload=pipeline.run(stream).payload
                    poses=payload.get_view_trajectory(0).matrix().detach().cpu().numpy()
                    finite=bool(np.isfinite(poses).all())
                    rotation_error=float(np.max(np.abs(np.linalg.det(poses[:,:3,:3])-1))) if finite else None
                    residual=measurement.get('normalized_weighted_rms')
                    complete=len(poses)==len(pixels)
                    valid=bool(complete and finite and rotation_error is not None and rotation_error<.01 and residual is not None and np.isfinite(residual) and residual<=.01)
                    row.update(status='valid' if valid else 'invalid_geometry',frames=len(poses),complete=complete,
                        finite=finite,rotation_determinant_max_error=rotation_error,backend_reprojection=measurement,
                        backend_residual_threshold=.01,backend_residual_units='image-size-normalized weighted RMS')
                    np.savez_compressed(directory/'poses.npz',c2w=poses,intrinsics=payload.intrinsics.detach().cpu().numpy())
                    shutil.rmtree(temporary)
                except Exception:
                    row.update(status='failed',error=traceback.format_exc())
                    print(row['error'],flush=True)
                finally:
                    # Preserve the canonical lossless archive and failure log.
                    # PNGs are a byte-reproducible adapter input, not unique evidence.
                    source=directory/('pixels.pt' if (directory/'pixels.pt').exists() else 'pixels.pt.gz')
                    if source.exists():
                        shutil.rmtree(temporary,ignore_errors=True)
                        row['canonical_rgb_retained']=str(source)
                        row['temporary_pngs_regenerable']=True
                write(directory/'pose.json',row)
                done+=1
                write(OUT/('pose_smoke_progress.json' if smoke else 'pose_progress.json'),
                    dict(state='running',completed=done,total=1 if smoke else TOTAL,latest=f"{case['case_id']}/{method}"))
                print('POSE',done,case['case_id'],method,row['status'],flush=True)
    if smoke:
        development=read(OUT/'cases/development-p000-e00/full_rollback/pose.json')
        if development.get('status')=='failed':
            raise RuntimeError('Development pose extraction failed; see pose_smoke.log')
        write(OUT/'pose_smoke_complete.json',dict(status='completed',method_events=done,
            development_pose_status=development.get('status'),formal_results=False))
    else:
        write(OUT/'pose_complete.json',dict(status='completed',method_events=done))


def smooth(values):
    import numpy as np
    return np.convolve(np.pad(values,(1,1),mode='edge'),np.ones(3)/3,mode='valid')


def signed_rate(poses,action):
    import numpy as np
    from scipy.spatial.transform import Rotation
    rotations=poses[:,:3,:3]
    if action in ['j','l','i','k']:
        relative=np.einsum('nji,njk->nik',rotations[:-1],rotations[1:])
        vectors=Rotation.from_matrix(relative).as_rotvec()
        axis,sign={'j':(1,-1),'l':(1,1),'i':(0,1),'k':(0,-1)}[action]
        rates=vectors[:,axis]*sign*FPS
    else:
        delta=poses[1:,:3,3]-poses[:-1,:3,3]
        local=np.einsum('nji,nj->ni',rotations[:-1],delta)
        axis,sign={'w':(2,1),'s':(2,-1),'a':(0,-1),'d':(0,1)}[action]
        rates=local[:,axis]*sign*FPS
    return smooth(np.r_[0.,rates])


def prehistory_scale(candidate,reference,n):
    import numpy as np
    x=candidate[:n,:3,3];y=reference[:n,:3,3]
    x=x-x.mean(0);y=y-y.mean(0)
    if (x*x).sum()<1e-10 or (y*y).sum()<1e-10: return None
    u,s,vt=np.linalg.svd(x.T@y)
    sign=np.ones(3);sign[-1]=np.linalg.det(vt.T@u.T)
    return float((s*sign).sum()/(x*x).sum())


def evaluate():
    import numpy as np
    cases=0
    for group in read(OUT/'manifest.json')['groups']:
        for case in events(group):
            root=OUT/'cases'/case['case_id'];e=case['event']
            action=group['requested_commands'][e-1]
            full_quality=read(root/'full_rollback/pose.json')
            full=np.load(root/'full_rollback/poses.npz')['c2w'] if full_quality.get('status')=='valid' else None
            results={}
            for method in group.get('methods',METHODS):
                directory=root/method;pose_quality=read(directory/'pose.json')
                row=dict(method=method,case=case,action=action,pose_status=pose_quality.get('status'),
                         reference_pose_status=full_quality.get('status'),actual_screen_response_measured=False)
                if full is None or pose_quality.get('status')!='valid':
                    row['status']='indeterminate_pose_or_reference'
                    results[method]=row;continue
                poses=np.load(directory/'poses.npz')['c2w']
                generation=read(directory/'generation.json')
                lo,split=generation['frame_ranges']['active'];hi=generation['frame_ranges']['following'][1]
                rates=signed_rate(poses,action);reference=signed_rate(full,action)
                scale=1.0
                if action in ['w','s','a','d']:
                    # A rotation-only shared history does not identify monocular translation scale.
                    history_commands=group['requested_commands'][max(0,e-9):e-1]
                    identifiable=any(c in ['w','s','a','d'] for c in history_commands)
                    scale=prehistory_scale(poses,full,lo) if identifiable else None
                    if scale is None or not np.isfinite(scale) or scale<=0:
                        row['status']='indeterminate_shared_history_translation_scale'
                        results[method]=row;continue
                    rates=rates*scale
                row['prehistory_translation_scale']=scale
                floor=.1*float(np.median(np.abs(reference[lo:hi])))
                usable=(reference>max(floor,0))
                row['reference_valid_frames']=int(usable[lo:hi].sum())
                row['reference_implements_command']=bool(row['reference_valid_frames'])
                if not row['reference_valid_frames']:
                    row['status']='indeterminate_reference_no_command_motion';results[method]=row;continue
                timing=read(directory/'timing.json').get('median',{})
                row['status']='evaluated'
                for tau in [.3,.5,.7]:
                    good=usable & (rates>=tau*reference) & (rates>0)
                    # Wait cannot implement the revised instruction in its
                    # already-running old-command chunk, even if pose noise
                    # happens to resemble the requested motion there.
                    search_start=split if method=='wait' else lo
                    onset=next((i for i in range(search_start,hi-1) if good[i] and good[i+1]),None)
                    response=None
                    if onset is not None and timing:
                        start,key=(lo,'current_pixels_ready_ms') if onset<split else (split,'following_pixels_ready_ms')
                        response=timing[key]+(onset-start)/FPS*1000
                    row[f'tau_{tau}']=dict(first_response_frame=onset,stale_frames=onset-lo if onset is not None else hi-lo,
                        window_no_response=onset is None,first_response_ms=response,
                        first_response_lower_bound_ms=timing.get('following_pixels_ready_ms',0)+(hi-split)/FPS*1000 if onset is None and timing else None,
                        speedup_vs_wait=None)
                write(directory/'response_curve.json',dict(rate=rates.tolist(),reference_rate=reference.tolist(),
                    valid_reference=usable.tolist(),active_range=[lo,split],following_range=[split,hi],
                    units='radians/sec for rotation or shared-history-aligned scene units/sec for translation'))
                results[method]=row
            for method,row in results.items():
                for tau in [.3,.5,.7]:
                    wait=results.get('wait',{}).get(f'tau_{tau}',{}).get('first_response_ms')
                    own=row.get(f'tau_{tau}',{}).get('first_response_ms')
                    if wait is not None and own is not None and own>0:
                        row[f'tau_{tau}']['speedup_vs_wait']=wait/own
                write(root/method/'response.json',row)
            cases+=1
    write(OUT/'response_complete.json',dict(status='completed',cases=cases))
    summarize()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','extract','evaluate'],required=True);a=p.parse_args()
    extract(smoke=a.phase=='smoke') if a.phase in ['smoke','extract'] else evaluate()
