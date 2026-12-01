from pathlib import Path
import sys,unittest,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.core import *
CFG=json.loads((ROOT/"config.json").read_text())
class TestClock(unittest.TestCase):
    def test_peak_before_quantile(self):
        p=np.array([[1.2,.2],[.2,1.2],[1.,.1],[.1,1.]])
        self.assertEqual(peak_center(p,.25,1),1.2)
        self.assertEqual(max(order_quantile(p[:,j],.75) for j in range(2)),1.)
    def test_maturity_and_issued_threshold(self):
        c=MatureCalibrator([.1]*6,CFG);r=c.issue(0,0,.5)
        obs=[.4]*361;obs[200]=1.4
        c.advance(359,obs[:360]);self.assertFalse(c.updates)
        c.advance(360,obs)
        row=c.updates[0];self.assertAlmostEqual(row["error"],1.4-.6)
        self.assertEqual(row["arrival"],360);self.assertLess(c.identity_error(),1e-12)
    def test_delayed_eight_lanes(self):
        c=MatureCalibrator([0.]*8,CFG,120);c.issue(0,0,.5)
        c.advance(360,[.4]*361);self.assertFalse(c.updates)
        c.advance(480,[.4]*481);self.assertEqual(len(c.updates),1)
    def test_expired_label_and_no_partial_peak(self):
        c=MatureCalibrator([0.]*6,CFG);c.issue(0,0,.5)
        obs=[.4]*361;obs[50]=np.nan
        c.advance(360,obs);self.assertFalse(c.updates);self.assertEqual(len(c.expired),1)
        self.assertEqual(c.version[0],0)
    def test_version_violation_and_prefix_permission(self):
        c=MatureCalibrator([0.]*6,CFG);c.issue(0,0,.5);c.version[0]=1
        with self.assertRaises(RuntimeError):c.advance(360,[.4]*361)
        with self.assertRaises(ValueError):c.advance(10,[.4]*100)
    def test_signed_threshold_and_odd_bounded_feedback(self):
        c=MatureCalibrator([-.2]*6,CFG);r=c.issue(0,0,.5)
        self.assertAlmostEqual(r["U"],.3)
        self.assertAlmostEqual(amplitude(.2,.1),-amplitude(-.2,.1),places=12)
        self.assertLess(abs(amplitude(100,.1)),1e-10)
    def test_insufficient_initialization(self):
        with self.assertRaises(ValueError):initialize([{"index":0,"y":1.,"b":.5}],6,.2)
    def test_alarm_threshold_uses_issued_bound_at_any_current_concentration(self):
        cfg = dict(CFG, history=8, horizon=6, target_start=3, stride=1)
        calibration = [{"index": i, "y": .5, "b": .5} for i in range(30)]
        issue_time = cfg["history"] - 1
        for current in (.8, 1.1):
            for bound, expected in ((1.0, 1), (.99, 0)):
                with self.subTest(current=current, bound=bound):
                    stream = np.full(cfg["history"], current)
                    cache = {issue_time: {"b": bound, "generation_seconds": .125}}
                    outputs, alarms, _, _ = replay(None, stream, calibration, cfg, cache=cache)
                    self.assertEqual(outputs[0]["U"], bound)
                    self.assertEqual(len(alarms), expected)

    def test_shared_delivery_trace_is_not_cached_runtime(self):
        cfg=dict(CFG,history=8,horizon=6,target_start=3,stride=1)
        cal=[{"index":i,"y":.4,"b":.5} for i in range(30)]
        cache={t:{"b":.5,"generation_seconds":.125} for t in range(7,24)}
        a,_,_,_=replay(None,np.full(24,.4),cal,cfg,0,"ECI",cache)
        b,_,_,_=replay(None,np.full(24,.4),cal,cfg,0,"OGD",cache)
        self.assertEqual([r["delivery"] for r in a],[r["delivery"] for r in b])
        self.assertAlmostEqual(a[0]["delivery"]-a[0]["time"],.125)
if __name__=="__main__":unittest.main()
