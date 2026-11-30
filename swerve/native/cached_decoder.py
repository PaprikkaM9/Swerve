"""Native causal VAE cache with an identical shared-history snapshot for every arm."""
from copy import deepcopy
import torch


class CachedDecoder:
 def __init__(self,model,owner,legacy):
  self.model=model;self.owner=owner;self.vae=owner.vae if model=='hy' else owner.pipeline.vae
  self.legacy=legacy;self.key=None;self.snapshot=None;self.history_rgb=None;self.count=0;self.parts=[]

 def clear(self):
  (self.vae if self.model=='hy' else self.vae.model).clear_cache()

 def consume(self,z):
  if self.model=='minwm':
   result=(self.vae.decode_to_pixel(z,use_cache=True)*.5+.5).clamp(0,1).cpu().float()
  else:
   from hyvideo.commons import auto_offload_model
   scaled=z/self.vae.config.scaling_factor
   if self.vae.config.shift_factor:scaled=scaled+self.vae.config.shift_factor
   parts=[]
   with torch.autocast('cuda',dtype=self.owner.vae_dtype,enabled=self.owner.vae_autocast_enabled), \
        auto_offload_model(self.vae,self.owner.execution_device,enabled=self.owner.enable_offloading):
    for i in range(scaled.shape[2]):
     self.vae._conv_idx=[0]
     kw=dict(feat_cache=self.vae._feat_map,feat_idx=self.vae._conv_idx)
     if self.count+i==0:kw['first_chunk']=True
     parts.append(self.vae.decoder(scaled[:,:,i:i+1],**kw))
    video=torch.cat(parts,2)
   result=(video/2+.5).clamp(0,1).cpu().float().permute(0,2,1,3,4)
  self.count+=z.shape[2 if self.model=='hy' else 1]
  self.parts.append(result)
  return result

 def prepare(self,z,key):
  """Called before receipt. Snapshot cloning is outside all request clocks."""
  vae=self.vae if self.model=='hy' else self.vae.model
  n=z.shape[2 if self.model=='hy' else 1]
  if self.key!=key:
   self.clear();self.count=0;self.parts=[];rgb=self.consume(z)
   self.snapshot=deepcopy(vae._feat_map);self.history_rgb=rgb;self.key=key;self.history_count=n
  else:
   vae._feat_map=deepcopy(self.snapshot);vae._conv_idx=[0]
   self.count=self.history_count;self.parts=[self.history_rgb]
  assert self.count==n

 def decode(self,z):
  axis=2 if self.model=='hy' else 1;n=z.shape[axis]
  if n<=self.count:
   # Privileged Full's old-source export occurs after both measured deliveries.
   # It is a distinct trajectory and must never be synthesized from another cache.
   return self.legacy(z)
  piece=z[:,:,self.count:n] if axis==2 else z[:,self.count:n]
  self.consume(piece)
  result=torch.cat(self.parts,1)
  return result.permute(0,2,1,3,4) if self.model=='hy' else result

