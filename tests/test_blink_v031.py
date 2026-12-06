import io,json,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from pdmm.blink_v031 import analyze_face_frames_v031, reviewed_summary, observation
from pdmm.review import default_review, update_event, add_missed_event, CONFIRMED_COMPLETE, CONFIRMED_PARTIAL, load_review,save_review,UNREVIEWED
import unified_core as u


def sample(centers=(2,4,6,8,10),amp=.19,fps=30,duration=60,gap=None,timestamp='container_pts'):
    t=np.arange(0,duration,1/fps); ear=np.full(len(t),.30)
    for c in centers: ear-=amp*np.exp(-.5*((t-c)/.065)**2)
    valid=np.ones(len(t),bool)
    if gap:
        valid[(t>=gap[0])&(t<=gap[1])]=False;ear[~valid]=np.nan
    f=SimpleNamespace(frames=pd.DataFrame(dict(time_sec=t,left_ear=ear,right_ear=ear,mean_ear=ear,face_detected=valid)),fps=fps,width=720,height=1280,face_detection_ratio=float(valid.mean()),timestamp_source=timestamp)
    fr,e,s=analyze_face_frames_v031(f)
    return f,fr,e,s

class Tests(unittest.TestCase):
    def test_standard(self):
        _,_,e,s=sample();self.assertEqual(s['confirmed_total'],5);self.assertEqual(s['valid_ibi_count'],4);self.assertAlmostEqual(s['ibi_cv_pct'],0);self.assertAlmostEqual(s['confirmed_rate_per_min'],5,places=2);self.assertTrue(s['timing_protocol_candidate']);self.assertGreater(s['mean_peak_closure_fraction'],0);json.dumps(s,allow_nan=False)
    def test_zero(self):
        _,_,e,s=sample(centers=());self.assertEqual(s['confirmed_total'],0);self.assertEqual(s['confirmed_rate_per_min'],0);self.assertIsNone(s['mean_event_duration_sec']);self.assertIn('candidate_number',e.columns);self.assertIsNone(s['ibi_cv_pct'])
    def test_shallow(self):
        _,_,e,s=sample(amp=.025);self.assertEqual(s['confirmed_total'],0);self.assertEqual(s['review_only'],5)
    def test_gap(self):
        _,_,e,s=sample(gap=(4.9,7.1));self.assertEqual(s['confirmed_total'],4);self.assertLess(s['effective_observation_sec'],58);self.assertEqual(s['valid_ibi_count'],2);self.assertIsNone(s['ibi_cv_pct'])
    def test_low_coverage(self):
        _,_,e,s=sample(gap=(11,31));self.assertIsNone(s['confirmed_rate_per_min']);self.assertFalse(s['timing_protocol_candidate'])
    def test_low_fps(self):
        _,_,e,s=sample(fps=15);self.assertIsNone(s['confirmed_rate_per_min'])
    def test_short(self):
        _,_,e,s=sample(duration=5);self.assertIn('nonstandard_duration',s['quality_flags']);self.assertFalse(s['timing_protocol_candidate'])
    def test_fallback(self):
        _,_,e,s=sample(timestamp='frame_count_fallback');self.assertIn('frame_count_timestamp_fallback',s['quality_flags']);self.assertFalse(s['timing_protocol_candidate'])
    def test_nonuniform_timestamp_gap(self):
        t=np.array([0,.03,.06,1.06,1.09]);f=pd.DataFrame(dict(time_sec=t,face_detected=True,left_ear=.3,right_ear=.3,mean_ear=.3));_,_,seg,s=observation(f,30);self.assertAlmostEqual(s['effective_observation_sec'],.09);self.assertNotEqual(seg[2],seg[3])
    def test_review_and_export(self):
        f,fr,e,s=sample(centers=(2,4,6,8));
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); subject={'subject_id':'TEST','group':'ET'}
            with patch.multiple(u,BLINK_DATA=p,BLINK_UPLOAD=p/'uploads',BLINK_REVIEW=p/'reviews'),patch.object(u,'analyze_video_v031',return_value=(f,fr,e,s)):
                a=u.run_blink(b'not-real-video','test.mp4',subject,'s1',protocol_self_report=True)
            review=a['review'];self.assertFalse(reviewed_summary(review,fr,s)['review_complete'])
            for r in review['events']:
                update_event(review,r['event_id'],CONFIRMED_COMPLETE,r['auto_start_sec'],r['auto_end_sec'],'','R')
            add_missed_event(review,CONFIRMED_PARTIAL,11.,11.2,'','R')
            with self.assertRaises(ValueError):add_missed_event(review,CONFIRMED_PARTIAL,11.1,11.3,'','R')
            review['full_review']=True;save_review(review,a['review_path'],a['review_csv'])
            res=reviewed_summary(review,fr,s);self.assertEqual(res['reviewed_total'],5);self.assertEqual(res['reviewed_partial'],1);self.assertAlmostEqual(res['reviewed_rate_per_min_full_video'],5,places=2)
            row=u.combined_summary_row(a,[],subject,'s1');self.assertEqual(row['blink_reviewed_total'],5);self.assertEqual(row['blink_confirmed_total'],4);self.assertTrue(row['blink_protocol_self_report'])
            with zipfile.ZipFile(io.BytesIO(u.build_combined_zip(a,[],subject,'s1'))) as z:
                self.assertIsNone(z.testzip());self.assertEqual(json.loads(z.read('blink/blink_reviewed_summary.json'))['reviewed_total'],5);self.assertEqual(json.loads(z.read('combined_summary.json'))['blink_confirmed_total'],4)
            reloaded=load_review(a['review_path'],a['video_path'],a['out']/'review_candidates.csv',a['out']/'frame_features.csv');self.assertTrue(reloaded['full_review']);self.assertEqual(len(reloaded['missed_events']),1)
            # Changed timestamp must not attach the old label to the same sequential ID.
            candidates=pd.read_csv(a['out']/'review_candidates.csv');candidates.loc[0,'start_sec']+=.03;candidates.to_csv(a['out']/'review_candidates.csv',index=False)
            reloaded=load_review(a['review_path'],a['video_path'],a['out']/'review_candidates.csv',a['out']/'frame_features.csv');self.assertFalse(reloaded['full_review']);self.assertEqual(reloaded['events'][0]['manual_label'],UNREVIEWED)
    def test_empty_export(self):
        f,fr,e,s=sample(centers=())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);subject={'subject_id':'ZERO'}
            with patch.multiple(u,BLINK_DATA=p,BLINK_UPLOAD=p/'uploads',BLINK_REVIEW=p/'reviews'),patch.object(u,'analyze_video_v031',return_value=(f,fr,e,s)):
                a=u.run_blink(b'not-real-video','test.mp4',subject,'s1')
            a['review']['full_review']=True
            self.assertEqual(reviewed_summary(a['review'],fr,s)['reviewed_total'],0)
            with zipfile.ZipFile(io.BytesIO(u.build_combined_zip(a,[],subject,'s1'))) as z:
                self.assertIsNone(z.testzip());self.assertEqual(json.loads(z.read('blink/blink_reviewed_summary.json'))['reviewed_total'],0)
if __name__=='__main__': unittest.main()
