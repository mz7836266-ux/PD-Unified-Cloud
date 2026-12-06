"""V0.3.1: original candidate detector + explicit valid observation and metrics.
Engineering thresholds, not clinical cutoffs. All times use decoded frame time axis.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import blink_v030 as old
from .review import CONFIRMED_COMPLETE, CONFIRMED_PARTIAL, metrics as review_metrics

VERSION = '0.3.2'
DEFAULT_PARAMS = old.DEFAULT_PARAMS.copy()
PROTOCOL = 'natural_fixation_v1'
GUIDE = ('先适应20秒（不录像），再正面录像60秒：自然注视固定的中性目标，正常眨眼、不说话、不读字、不刻意控制眨眼。'
         '光线均匀、双眼清晰，建议1080p、30 fps及以上（60 fps更佳）。记录眼镜、眼部疾病、干眼及用药状态。'
         '请上传仅包含正式观察的片段；旧视频可探索分析，不视为标准采集。')

def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def _stats(xs):
    a = np.array([v for x in xs if (v := _num(x)) is not None], dtype=float)
    return (float(a.mean()), float(np.median(a)), float(a.std(ddof=1)/a.mean()*100) if len(a)>=2 and a.mean()>0 else None) if len(a) else (None,None,None)

def observation(frames, fps):
    t = frames['time_sec'].to_numpy(float)
    dt = np.diff(t)
    good_dt = dt[np.isfinite(dt) & (dt>0)]
    step = float(np.median(good_dt)) if len(good_dt) else 1/max(float(fps),1)
    # Conservative: only intervals bounded by two valid frames; no extrapolation beyond last frame.
    valid = frames['face_detected'].map(lambda x: str(x).lower() in ('true','1','1.0')).to_numpy(bool)
    for col in ('left_ear','right_ear','mean_ear'):
        v = pd.to_numeric(frames[col],errors='coerce').to_numpy(float)
        valid &= np.isfinite(v) & (v>=0)
    if len(t): valid &= np.isfinite(t)
    gap_limit = max(2.5*step, .075)
    valid_edges = valid[:-1] & valid[1:] & np.isfinite(dt) & (dt>0) & (dt<=gap_limit)
    total = float(t[-1]-t[0]) if len(t)>1 and np.isfinite(t).all() and np.all(dt>0) else 0.
    effective = float(dt[valid_edges].sum()) if total>0 else 0.
    segments = np.zeros(len(t),dtype=int)
    if len(t)>1: segments[1:]=np.cumsum(~valid_edges)
    return t,valid,segments,{'duration_sec':total,'effective_observation_sec':effective,'valid_observation_ratio': effective/total if total else 0.,'median_frame_interval_ms':step*1000,'effective_fps':1/step if step>0 and len(good_dt) else None,'gap_limit_sec':gap_limit,'invalid_frame_count':int((~valid).sum()),'invalid_edge_count':int((~valid_edges).sum()),'max_frame_interval_ms':float(good_dt.max()*1000) if len(good_dt) else None}

def _event_segment(t, valid, segments, start,end):
    if len(t)<2 or start is None or end is None or end<=start or not np.isfinite(t).all() or np.any(np.diff(t)<=0): return None
    # Candidate times rounded to 4 decimal places by original detector.
    if start<t[0]-.00011 or end>t[-1]+.00011: return None
    i=max(0,int(np.searchsorted(t,start+.00011,side='right'))-1)
    j=min(len(t)-1,int(np.searchsorted(t,end-.00011,side='left')))
    if j<=i or not valid[i:j+1].all() or segments[i]!=segments[j]: return None
    return int(segments[i])

def detect_blink_events_v031(frames, fps, params=None):
    p={**DEFAULT_PARAMS,**(params or {})}
    events, base_summary=old.detect_blink_events_v030(frames,fps,p)
    # V0.3.0 returns early if no strict candidates, skipping relaxed search.
    if events.empty:
        relaxed=old._review_candidates(frames,events,fps,p)
        if not relaxed.empty:
            events=relaxed.copy()
            events['v030_reason']='低幅度浅瞬目候选，需人工复核'
    events=events.copy().sort_values('start_sec').reset_index(drop=True)
    events['event_number']=np.arange(1,len(events)+1)
    events['detector_version']=VERSION
    events['v030_original_status']=events['v030_status']
    t,valid,segments,quality=observation(frames,fps)
    event_segments=[]; flags=[]
    for i,e in events.iterrows():
        a,b=_num(e.get('start_sec')),_num(e.get('end_sec'))
        seg=_event_segment(t,valid,segments,a,b)
        reasons=[]
        if seg is None: reasons.append('invalid_or_interrupted_interval')
        if a is not None and b is not None and len(t) and (a<=t[0]+.00011 or b>=t[-1]-.00011): reasons.append('boundary_event')
        if str(e.get('single_frame_candidate',False)).lower()=='true': reasons.append('single_frame_candidate')
        if a is not None and b is not None and b-a>float(p['max_duration_sec'])+.00011: reasons.append('prolonged_closure')
        if a is not None and b is not None and b-a<float(p['min_duration_sec'])-.00011: reasons.append('short_duration')
        if '追踪失败' in str(e.get('review_reasons','')): reasons.append('tracking_failure_near_event')
        if reasons and e['v030_status']=='confirmed':
            events.at[i,'v030_status']='review_only'
            events.at[i,'v030_reason']='；'.join(reasons)
            events.at[i,'review_required']=True
            events.at[i,'review_reasons']='；'.join(reasons)
        event_segments.append(seg); flags.append(';'.join(reasons))
    events['observation_segment']=pd.array(event_segments,dtype='Int64')
    events['v031_quality_flags']=flags
    events['counted_for_rate']=events['v030_status'].eq('confirmed')
    # Stable IDs shared by table and review (suppressed candidates are not reviewed).
    events['candidate_number']=pd.array([None]*len(events),dtype='Int64')
    idx=events.index[events['v030_status']!='duplicate_suppressed']
    events.loc[idx,'candidate_number']=np.arange(1,len(idx)+1)
    confirmed=events[events['counted_for_rate']].sort_values('start_sec')
    durations=confirmed['end_sec']-confirmed['start_sec']
    amp=confirmed['peak_closure_mean']
    intervals=[]; prev=None
    for _, e in confirmed.iterrows():
        if prev is not None and pd.notna(e['observation_segment']) and e['observation_segment']==prev['observation_segment'] and e['start_sec']>=prev['end_sec']:
            # An unresolved candidate between two confirmed events makes the IBI ambiguous.
            intervening=events[(events['v030_status']=='review_only') & (events['start_sec']>=prev['start_sec']) & (events['start_sec']<=e['start_sec'])]
            if intervening.empty: intervals.append(float(e['start_sec']-prev['start_sec']))
        prev=e
    dm,dmed,dcv=_stats(durations); am,amed,_=_stats(amp); im,imed,icv=_stats(intervals)
    n=len(confirmed); partial=int((confirmed['event_class']=='部分瞬目候选').sum()); complete=int((confirmed['event_class']=='完整瞬目候选').sum())
    warnings=[]
    if not 58<=quality['duration_sec']<=62: warnings.append('nonstandard_duration')
    if quality['valid_observation_ratio']<.9: warnings.append('low_valid_observation_ratio')
    if quality['effective_fps'] is None or quality['effective_fps']<25: warnings.append('low_sampling_rate')
    if quality['invalid_edge_count']: warnings.append('tracking_or_timing_gaps')
    if len(intervals)<3: warnings.append('few_valid_intervals')
    usable=quality['effective_observation_sec']>0 and quality['valid_observation_ratio']>=.8 and (quality['effective_fps'] or 0)>=25
    summary={**base_summary,**quality,'detector_version':VERSION,'candidate_detector_version':old.VERSION,'all_params':p,
      'confirmed_total':n,'confirmed_complete':complete,'confirmed_partial':partial,'review_only':int((events['v030_status']=='review_only').sum()),'duplicate_suppressed':int((events['v030_status']=='duplicate_suppressed').sum()),'all_candidates':len(events),
      'confirmed_rate_per_min':n/quality['effective_observation_sec']*60 if usable else None,'auto_rate_usable':bool(usable),
      'confirmed_partial_fraction':partial/n if n else None,'mean_event_duration_sec':dm,'median_event_duration_sec':dmed,'event_duration_cv_pct':dcv,
      'mean_peak_closure_fraction':am,'median_peak_closure_fraction':amed,'valid_ibi_count':len(intervals),'mean_ibi_sec':im,'median_ibi_sec':imed,'ibi_cv_pct':icv if len(intervals)>=3 else None,
      'quality_flags':warnings,'computable':bool(usable),'timing_protocol_candidate':bool(usable and 58<=quality['duration_sec']<=62 and quality['valid_observation_ratio']>=.9),
      'interpretation_note':'仅自动确认候选；频率分母为有效观察时长。持续时间为事件首尾帧跨度，不是完全闭眼持续时间；幅度为EAR相对基线下降，不是物理眼睑闭合百分比。阈值为工程质控，不是诊断界值。'}
    return events,summary

def analyze_face_frames_v031(face, params=None):
    p={**DEFAULT_PARAMS,**(params or {})}
    core=old.load_blink_core()
    frames,_,_=core.analyze_frame_data(face.frames,face.fps,face.width,face.height,**old._core_params(p))
    events,s=detect_blink_events_v031(frames,face.fps,p)
    s.update({'fps':float(face.fps),'width':int(face.width),'height':int(face.height),'face_detection_ratio':float(face.face_detection_ratio),'timestamp_source':face.timestamp_source})
    if face.timestamp_source!='container_pts':
        s['quality_flags'].append('frame_count_timestamp_fallback'); s['timing_protocol_candidate']=False
    return frames,events,s

def analyze_video_v031(video_path, params=None):
    from .face_pass import extract_face_pass
    face=extract_face_pass(video_path)
    frames,events,s=analyze_face_frames_v031(face,params)
    s['source_video']=str(video_path)
    return face,frames,events,s

def reviewed_summary(review, frames, summary):
    # Human-reviewed full video frequency uses full duration, unlike automatic rate.
    r=review_metrics(review); total=summary.get('duration_sec',0)
    out={'reviewed_comparable_count':None,'reviewed_rate_per_min_effective':None,
         'reviewed_effective_observation_sec':None,'reviewed_auto_eligible':False,
         'reviewed_same_segment_ibi_cv_pct':None,'reviewed_same_segment_ibi_n':None,
         'review_complete':False,'reviewed_total':None,'reviewed_complete':None,'reviewed_partial':None,'reviewed_rate_per_min_full_video':None,'reviewed_partial_fraction':None,'reviewed_mean_duration_sec':None,'reviewed_ibi_cv_pct':None,'reviewed_valid_ibi_count':None,'review_issue':r.get('reason','')}
    if not r['detection_complete']: return out
    rows=sorted([e for e in review['events']+review['missed_events'] if e['manual_label'] in (CONFIRMED_COMPLETE,CONFIRMED_PARTIAL)],key=lambda e:e['manual_start_sec'])
    prev_end=-1.; prev_start=None; intervals=[]; durations=[]
    for e in rows:
        a,b=float(e['manual_start_sec']),float(e['manual_end_sec'])
        if not 0<=a<b<=total+.00011 or a<prev_end-.00011:
            out['review_issue']='人工事件时间越界或互相重叠，请修正后导出。';return out
        if prev_start is not None: intervals.append(a-prev_start)
        prev_start=a;prev_end=b;durations.append(b-a)
    n=len(rows);part=sum(e['manual_label']==CONFIRMED_PARTIAL for e in rows);dm,_,_=_stats(durations);_,_,cv=_stats(intervals)
    out.update(review_complete=True,reviewed_total=n,reviewed_complete=n-part,reviewed_partial=part,reviewed_rate_per_min_full_video=n/total*60 if total>0 else None,reviewed_partial_fraction=part/n if n else None,reviewed_mean_duration_sec=dm,reviewed_ibi_cv_pct=cv if len(intervals)>=3 else None,reviewed_valid_ibi_count=len(intervals),review_issue='')
    t, valid, segments, quality = observation(frames, summary.get('fps', 30))
    # Segment containment uses the same timing and validity rules as the automatic detector.
    mapped = [
        (_event_segment(t, valid, segments, float(e['manual_start_sec']), float(e['manual_end_sec'])),
         float(e['manual_start_sec']))
        for e in rows
    ]
    comparable = sum(seg is not None for seg, _ in mapped)
    same_segment_intervals = [
        b-a for (left,a),(right,b) in zip(mapped,mapped[1:]) if left is not None and right == left
    ]
    effective = quality['effective_observation_sec']
    usable = bool(summary.get('auto_rate_usable') and effective > 0)
    out.update(reviewed_comparable_count=comparable,
               reviewed_rate_per_min_effective=60*comparable/effective if usable else None,
               reviewed_effective_observation_sec=effective,
               reviewed_auto_eligible=bool(usable and summary.get('timing_protocol_candidate') and
                                           summary.get('protocol_self_report')),
               reviewed_same_segment_ibi_n=len(same_segment_intervals),
               reviewed_same_segment_ibi_cv_pct=_stats(same_segment_intervals)[2]
                   if len(same_segment_intervals)>=3 else None)
    return out
