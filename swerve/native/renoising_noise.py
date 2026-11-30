"""Independent event noise; never advances the sampler's shared RNG."""
OFFSET=62026026


def event_seed(group,case):
    return OFFSET+1000*int(group['seed'])+int(case['event'])


def event_noise(like,group,case):
    import torch
    generator=torch.Generator(device=like.device).manual_seed(event_seed(group,case))
    return torch.randn(like.shape,device=like.device,dtype=like.dtype,generator=generator)


def metadata(group,case):
    return dict(seed=event_seed(group,case),seed_offset=OFFSET,entry_evaluation_1based=3,
        clean_source='Last prearrival clean prediction',independent_generator=True,
        later_native_noise_plan_unchanged=True)
