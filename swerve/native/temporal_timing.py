import statistics

def formal_motion(spec,method,timing,tau):
    from .temporal_response import motion
    result=motion(spec,method,tau=tau)
    repeated=spec['setting']=='second_interruption'
    samples=timing['samples']
    for ordinal,s in enumerate(result['segments']):
        onset=s.get('first_response_frame')
        if s.get('status')!='evaluated' or onset is None:
            s['first_response_ms']=None;continue
        lo,key=(32,'current_pixels_ready_ms') if onset<48 else (48,'following_pixels_ready_ms')
        values=[]
        for sample in samples:
            arrival_offset=sample['first_request_to_current_pixels_ms']-sample['current_pixels_ready_ms'] if repeated and ordinal==0 else 0
            values.append(sample[key]+arrival_offset+(onset-lo)/24*1000)
        s['first_response_ms']=statistics.median(values)
        s['clock_origin']='First request arrival' if repeated and ordinal==0 else 'Second request arrival' if repeated else 'Only request arrival'
        s['response_samples_ms']=values
    primary=(result['segments'][-1] if repeated else result['segments'][0]) if result['segments'] else {}
    result.update(primary_request=2 if repeated else 1,first_response_ms=primary.get('first_response_ms'),
        stale_frames=primary.get('stale_frames') if primary.get('status')=='evaluated' else None,
        window_no_response=primary.get('window_no_response'),response_definition='Native CPU RGB delivery + 24fps playback offset; simulated display, not real screen capture',tau=tau)
    return result
