"""Streamlit view helpers for Blink V0.3.2."""
from .blink_v031 import GUIDE, reviewed_summary

FLAGS={'nonstandard_duration':'录像不是标准60秒','low_valid_observation_ratio':'有效观察时长不足90%','low_sampling_rate':'有效采样率低于25 Hz','tracking_or_timing_gaps':'存在追踪或帧时间间断','few_valid_intervals':'有效间隔少于3个，CV不报告','frame_count_timestamp_fallback':'时间戳来自帧号估算，非逐帧验证'}

def _fmt(value, scale=1, suffix='', digits=1):
    return '—' if value is None else f'{value*scale:.{digits}f}{suffix}'

def capture_context(st, prefix):
    with st.expander('采集条件记录（建议填写）'):
        eye = st.selectbox('干眼或眼部疾病', ['未填写','无自报','有自报'],key=prefix+'_eye')
        glasses=st.selectbox('是否戴眼镜',['未填写','无','有'],key=prefix+'_glasses')
        notes=st.text_input('其他干扰因素（不填写身份信息）',key=prefix+'_notes')
    return {'eye_condition':eye,'glasses':glasses,'notes':notes}

def show_metrics(st, analysis, manual=False):
    s=analysis['summary']
    st.markdown('**V0.3.2 瞬目量化及质量控制**')
    a,b,c=st.columns(3)
    a.metric('有效观察时长',_fmt(s.get('effective_observation_sec'),suffix=' s'))
    b.metric('有效观察比例',_fmt(s.get('valid_observation_ratio'),100,'%'))
    c.metric('自动瞬目频率',_fmt(s.get('confirmed_rate_per_min'),suffix=' 次/min'))
    a,b,c=st.columns(3)
    a.metric('事件平均时长',_fmt(s.get('mean_event_duration_sec'),1000,' ms'))
    b.metric('平均相对EAR闭合幅度',_fmt(s.get('mean_peak_closure_fraction'),100,'%'))
    c.metric('部分瞬目比例（自动）',_fmt(s.get('confirmed_partial_fraction'),100,'%'))
    a,b,c=st.columns(3)
    a.metric('平均起点间隔',_fmt(s.get('mean_ibi_sec'),suffix=' s',digits=2))
    b.metric('瞬目间隔CV',_fmt(s.get('ibi_cv_pct'),suffix='%'))
    c.metric('有效间隔数',s.get('valid_ibi_count',0))
    st.caption(f"实际采样约 {_fmt(s.get('effective_fps'),suffix=' Hz')} · 时间来源：{s.get('timestamp_source','未记录')} · 事件时长为起止帧跨度，不是完全闭眼时长；EAR相对幅度不等于物理闭合百分比。")
    flags=s.get('quality_flags',[])
    if flags: st.warning('质控提示：'+'；'.join(FLAGS.get(x,x) for x in flags))
    st.caption('自动频率仅计入自动确认事件（待复核候选不计入），以有效追踪时长为分母；不足80%或采样率低于25 Hz不报告频率。60秒及90%等为拟定工程标准，并非临床界值。')
    st.caption('采集规范自报：'+('符合' if s.get('protocol_self_report') else '未确认/非标准')+'；时序条件：'+('符合拟定条件' if s.get('timing_protocol_candidate') else '不符合或未确认'))
    if manual:
        r=reviewed_summary(analysis['review'],analysis['frames'],s)
        st.markdown('**整段人工复核后的独立结果**')
        if not r['review_complete']:
            st.info(r['review_issue'] or '未完成整段复核。')
        else:
            a,b,c=st.columns(3)
            a.metric('人工确认总次数',r['reviewed_total'])
            b.metric('全视频人工频率',_fmt(r['reviewed_rate_per_min_full_video'],suffix=' 次/min'))
            c.metric('部分瞬目比例',_fmt(r['reviewed_partial_fraction'],100,'%'))
            a,b=st.columns(2)
            a.metric('人工事件平均时长',_fmt(r['reviewed_mean_duration_sec'],1000,' ms'))
            b.metric('人工瞬目间隔CV',_fmt(r['reviewed_ibi_cv_pct'],suffix='%'))
            st.metric('同有效片段人工频率',_fmt(r['reviewed_rate_per_min_effective'],suffix=' 次/min'))
            st.caption('人工频率使用整段视频时长，包含人工可见但算法追踪失败的区间；与自动有效时长频率分母不同。')
