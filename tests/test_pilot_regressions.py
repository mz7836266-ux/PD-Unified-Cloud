import math
from types import SimpleNamespace
import numpy as np
import pandas as pd
from unittest.mock import patch

from pdmm.blink_v031 import observation, reviewed_summary
from pdmm.review import CONFIRMED_COMPLETE
from pdvoice.dsp import tremor_index
from pdvoice.summary import session_feature_row


def test_review_rates_use_distinct_denominators_and_skip_gap_intervals():
    t=np.arange(0,10.01,.05)
    valid=(t<4)|(t>5)
    frame=pd.DataFrame({"time_sec":t,"face_detected":valid,**{
        key:np.where(valid,.3,np.nan) for key in ["left_ear","right_ear","mean_ear"]}})
    _,_,_,q=observation(frame,20)
    rows=[dict(manual_start_sec=a,manual_end_sec=a+.1,manual_label=CONFIRMED_COMPLETE)
          for a in [1,2,4.5,6,7,8]]
    with patch("pdmm.blink_v031.review_metrics",return_value={"detection_complete":True}):
        result=reviewed_summary({"events":rows,"missed_events":[]},frame,
            {**q,"auto_rate_usable":True,"fps":20,"timing_protocol_candidate":True,"protocol_self_report":True})
    assert result["reviewed_total"]==6
    assert result["reviewed_comparable_count"]==5
    assert math.isclose(result["reviewed_rate_per_min_effective"],300/q["effective_observation_sec"])
    assert result["reviewed_rate_per_min_full_video"]==36
    assert result["reviewed_same_segment_ibi_n"]==3


def test_voice_modulation_requires_contiguous_well_sampled_data():
    t=np.arange(0,4,.01)
    f0=120*2**(.02*np.sin(2*np.pi*5*t))
    good=np.ones_like(t,dtype=bool)
    assert tremor_index(f0,t,good)>.98
    assert np.isnan(tremor_index(f0,t,np.arange(len(t))%2==0))
    assert np.isnan(tremor_index(f0[:100],t[:100],good[:100]))
    assert np.isnan(tremor_index(np.full_like(t,120),t,good))


def test_unchecked_reading_rates_excluded_only_from_feature_row():
    r=SimpleNamespace(task="reading",session="s1",subject={"subject_id":"TEST"},
        recorded_at="2026-12-06",metrics={"reading_rate_syl_per_s":3.0,"pause_ratio":.2},
        quality={"ok":True,"reading_rate_eligible":False},flags=[])
    row=session_feature_row([r],session="s1")
    assert row["reading_reading_rate_syl_per_s"] is None
    assert row["reading_pause_ratio"]==.2
    assert r.metrics["reading_rate_syl_per_s"]==3
    r.quality["reading_rate_eligible"]=True
    assert session_feature_row([r],session="s1")["reading_reading_rate_syl_per_s"]==3
