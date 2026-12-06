import unittest
from pathlib import Path
from unittest.mock import patch
import io, zipfile
from cloud_session import session_root
from pdvoice.audio import wav_bytes
from pdvoice.synthetic import synth_vowel
from pdvoice.store import RecordStore
from test_blink_v031 import sample
import unified_core as u

class CloudStorageTests(unittest.TestCase):
    def test_session_isolation(self):
        a, b = {}, {}
        x, y = session_root(a), session_root(b)
        try:
            self.assertNotEqual(x, y)
            self.assertEqual(x, session_root(a))
            subject = {'subject_id':'TEST','group':'ET'}
            audio = wav_bytes(synth_vowel(duration_s=5, f0_hz=120), 16000)
            results, errors = u.run_voice({'vowel':(audio,'synthetic.wav')}, subject,'s1',data_root=x)
            self.assertFalse(errors,errors)
            self.assertEqual(len(results),1)
            self.assertAlmostEqual(results[0].metrics['f0_median_hz'],120,delta=3)
            self.assertEqual(len(RecordStore(x/'runtime/voice_records.sqlite3').load_subject('TEST')),1)
            self.assertEqual(RecordStore(y/'runtime/voice_records.sqlite3').load_subject('TEST'),[])
            with patch.object(u,'analyze_video_v031',return_value=sample()):
                first=u.run_blink(b'synthetic placeholder','test.mp4',subject,'s1',data_root=x)
                second=u.run_blink(b'synthetic placeholder','test.mp4',subject,'s1',data_root=y)
            self.assertNotEqual(first['video_path'],second['video_path'])
            self.assertTrue(first['video_path'].is_relative_to(x))
            self.assertTrue(second['review_path'].is_relative_to(y))
            with zipfile.ZipFile(io.BytesIO(u.build_combined_zip(first,results,subject,'s1'))) as z:
                self.assertIsNone(z.testzip()); self.assertIn('combined_summary.json',z.namelist())
        finally:
            a['_pd_cloud_tempdir'].cleanup(); b['_pd_cloud_tempdir'].cleanup()
        self.assertFalse(x.exists()); self.assertFalse(y.exists())

if __name__=='__main__': unittest.main()
