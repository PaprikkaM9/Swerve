"""Five VBench dimensions on native lossless RGB."""
import time
import typing

import torch
from pathlib import Path
import numpy as np
from .assets import VBENCH_CACHE as CACHE

class Metrics:
    def __init__(self, dynamic=False):
        import clip
        import vbench.subject_consistency as subject
        import vbench.background_consistency as background
        import vbench.aesthetic_quality as aesthetic
        import vbench.motion_smoothness as motion
        import vbench.imaging_quality as imaging
        from pyiqa.archs.musiq_arch import MUSIQ
        self.subject,self.background,self.aesthetic,self.motion,self.imaging=subject,background,aesthetic,motion,imaging
        for module in [subject,background,aesthetic,motion,imaging]:
            module.tqdm=lambda values,**kwargs:values
        self.musiq=MUSIQ(pretrained_model_path=str(CACHE/'pyiqa_model/musiq_spaq_ckpt-358bb6af.pth')).eval().cuda()
        self.last_musiq_frame_scores=None
        self.dino=torch.hub.load(str(CACHE/'dino_model/facebookresearch_dino_main'),
                                 'dino_vitb16',source='local',pretrained=False).eval()
        self.dino.load_state_dict(torch.load(CACHE/'dino_model/dino_vitbase16_pretrain.pth',
                                            map_location='cpu',weights_only=True))
        self.dino=self.dino.cuda()
        self.clip_b,self.clip_preprocess=clip.load(str(CACHE/'clip_model/ViT-B-32.pt'),device='cuda')
        self.clip_l,_=clip.load(str(CACHE/'clip_model/ViT-L-14.pt'),device='cuda')
        self.aesthetic_head=aesthetic.get_aesthetic_model(str(CACHE/'aesthetic_model/emb_reader')).cuda()
        with torch.serialization.safe_globals([typing.OrderedDict]):
            self.smooth=motion.MotionSmoothness(str(Path(motion.__file__).parent/'third_party/amt/cfgs/AMT-S.yaml'),
                                                str(CACHE/'amt_model/amt-s.pth'),'cuda')
        self.dynamic=None
        if dynamic:
            from easydict import EasyDict
            from vbench.dynamic_degree import DynamicDegree
            self.dynamic=DynamicDegree(EasyDict(model=str(CACHE/'raft_model/models/raft-things.pth'),
                                                small=False,mixed_precision=False,alternate_corr=False),'cuda')

    def score(self,pixels,motion_override=None,imaging_override=None):
        # Native I/O functions would read these exact RGB uint8 frames from MP4.
        # Injecting them here avoids a lossy encoding and persistent frame caches.
        array=pixels.permute(0,2,3,1).contiguous().numpy()
        # Match vbench.utils.load_video exactly: torch.Tensor(uint8 RGB) is
        # float32 before Resize, despite the upstream comment saying uint8.
        loaded=torch.Tensor(array).permute(0,3,1,2)
        for module in [self.subject,self.background,self.aesthetic,self.imaging]:
            module.load_video=lambda path: loaded
        rgb=[frame for frame in array]
        self.smooth.fp.get_frames=lambda path:rgb
        path='lossless_in_memory.mp4'
        values={}
        timings={}
        funcs=[('subject_consistency',lambda:self.subject.subject_consistency(self.dino,[path],'cuda',False)[1][0]['video_results']),
               ('background_consistency',lambda:self.background.background_consistency(self.clip_b,self.clip_preprocess,[path],'cuda',False)[1][0]['video_results']),
               ('aesthetic_quality',lambda:self.aesthetic.laion_aesthetic(self.aesthetic_head,self.clip_l,[path],'cuda')[1][0]['video_results'])]
        if motion_override is None:
            funcs.append(('motion_smoothness',lambda:self.smooth.motion_score(path)))
        else:
            values['motion_smoothness']=motion_override
            timings['motion_smoothness']=0.0
        if self.dynamic:
            # Native get_frames samples at round(input_fps/8); both inputs are 16fps.
            self.dynamic.get_frames=lambda path:[pixels[i:i+1].float().cuda() for i in range(0,len(pixels),2)]
            funcs.append(('dynamic_degree',lambda:float(self.dynamic.infer(path))))
        for name,func in funcs:
            begin=time.perf_counter()
            values[name]=float(func())
            torch.cuda.synchronize()
            timings[name]=time.perf_counter()-begin
            if not np.isfinite(values[name]):
                raise ValueError((name,values[name]))
        begin=time.perf_counter()
        if imaging_override is None:
            images=self.imaging.transform(loaded,'longer')
            frame_scores=[float(self.musiq(image.unsqueeze(0).cuda()).item()) for image in images]
            self.last_musiq_frame_scores=frame_scores
            values['imaging_quality']=float(np.mean(frame_scores))/100
        else:
            values['imaging_quality']=imaging_override
            self.last_musiq_frame_scores=None
        torch.cuda.synchronize()
        timings['imaging_quality']=time.perf_counter()-begin
        return values,timings
