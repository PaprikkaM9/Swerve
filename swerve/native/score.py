"""Lossless full-resolution consistency and the verified five VBench dimensions."""
import argparse
import json
import math
import os
from pathlib import Path
import time

from .common import OUT, METHODS, FPS, TOTAL, CHUNK, load_rgb, read, write, events, summarize

from .assets import METRIC_CACHE

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  TORCH_HOME=os.environ.get('SWERVE_METRIC_TORCH_HOME',str(METRIC_CACHE/'torch')),
                  HF_HOME=str(METRIC_CACHE/'huggingface'),OMP_NUM_THREADS='4')


REFERENCE = 'full_rollback'


def consistency(model, candidate, reference):
    import torch
    from pyiqa.archs.ssim_arch import ssim
    values=[]; similarities=[]; psnrs=[]; mse_values=[]
    for start in range(0,len(candidate),4):
        a=candidate[start:start+4].float()/255
        b=reference[start:start+4].float()/255
        values.extend(model(a*2-1,b*2-1).flatten().tolist())
        similarities.extend(ssim(a.double(),b.double(),data_range=1.,downsample=False).flatten().tolist())
        mses=(a-b).square().mean(dim=(1,2,3)).tolist()
        mse_values.extend(mses)
        psnrs.extend([-10*math.log10(v) if v>0 else None for v in mses])
    mse=sum(mse_values)/len(mse_values)
    return dict(lpips=sum(values)/len(values),ssim=sum(similarities)/len(similarities),
        psnr_db=sum(psnrs)/len(psnrs) if all(v is not None for v in psnrs) else None,
        psnr_global_mse_db=-10*math.log10(mse) if mse>0 else None,
        psnr_null_reason='positive_infinity_from_exact_equal_frame' if any(v is None for v in psnrs) else None,
        lpips_frames=values,ssim_frames=similarities,psnr_frames_db=psnrs,frames=len(candidate))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['quality','vbench'],required=True)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    import torch
    import numpy as np
    torch.set_num_threads(4); torch.set_grad_enabled(False)
    if args.phase=='quality':
        import lpips
        model=lpips.LPIPS(net='alex',verbose=False).eval().requires_grad_(False)
    else:
        torch.backends.cuda.matmul.allow_tf32=False
        from .vbench import Metrics
        model=Metrics()
    last_summary=0.0
    while True:
        completed=0
        for group in read(OUT/'manifest.json')['groups']:
            for case in events(group):
                root=OUT/'cases'/case['case_id']
                if not (root/REFERENCE/'generation.json').exists(): continue
                reference=None
                for method in group.get('methods',METHODS):
                    directory=root/method; destination=directory/f'{args.phase}.json'
                    if destination.exists():
                        completed+=1; continue
                    generation=read(directory/'generation.json')
                    if not generation: continue
                    candidate=load_rgb(directory)
                    if reference is None: reference=load_rgb(root/REFERENCE)
                    result=dict(input='lossless_uint8_RGB',processing_version='official_float32_input_v2',
                                native_fps=FPS,reference=f'matched {REFERENCE}',method=method,case=case)
                    if args.phase=='quality':
                        for window in ['active','following']:
                            lo,hi=generation['frame_ranges'][window]
                            result[window]=consistency(model,candidate[lo:hi],reference[lo:hi])
                        extra=globals().get('NATIVE_REFERENCE_ROOT')
                        if extra is not None and method=='full_rollback':
                            native_dir=Path(extra)/'cases'/case['case_id']/'full_rollback'
                            native_rgb=load_rgb(native_dir)
                            native_gen=read(native_dir/'generation.json')
                            assert native_gen['frame_ranges']==generation['frame_ranges']
                            result['accelerator_full_vs_native']={}
                            for window in ['active','following']:
                                lo,hi=generation['frame_ranges'][window]
                                result['accelerator_full_vs_native'][window]=consistency(model,candidate[lo:hi],native_rgb[lo:hi])
                        # Paper anchor mapping differs from native chunk-delivery windows.
                        origin=generation['pixel_origin']; e=case['event']
                        for window,(lo,hi) in {'active':(4*e,4*(e+CHUNK)),
                                              'following':(4*(e+CHUNK),4*(e+2*CHUNK))}.items():
                            lo=max(0,lo-origin); hi=min(len(candidate),hi-origin)
                            if lo<hi:
                                result['paper_anchor_'+window]=consistency(model,candidate[lo:hi],reference[lo:hi])
                    else:
                        for window in ['active','following','joint']:
                            lo,hi=generation['frame_ranges'][window]
                            values,timings=model.score(candidate[lo:hi])
                            result[window]=dict(scores=values,mean5=float(np.mean(list(values.values()))),
                                frame_range=[lo,hi],timings_seconds=timings)
                    write(destination,result)
                    completed+=1
                    write(OUT/f'{args.phase}_progress.json',dict(state='running',completed=completed,total=TOTAL,
                        latest=f"{case['case_id']}/{method}"))
                    # Per-case files remain immediate. Re-reading the whole
                    # growing result tree after every item causes unnecessary
                    # shared-disk I/O, especially during fast VBench scoring.
                    if time.monotonic()-last_summary>=60:
                        summarize();last_summary=time.monotonic()
                    print('SCORED',args.phase,completed,case['case_id'],method,flush=True)
        if not args.follow or (OUT/'generation_complete.json').exists():
            if completed!=TOTAL:
                raise RuntimeError(f'{args.phase}: expected {TOTAL} completed method-events, found {completed}')
            write(OUT/f'{args.phase}_complete.json',dict(status='completed',method_events=completed))
            summarize()
            break
        time.sleep(5)


if __name__=='__main__': main()
