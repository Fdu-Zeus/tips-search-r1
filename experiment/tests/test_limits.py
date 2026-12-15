from tips.limits import ALPHA,check_trend,approved,refresh_interval,annotate
from tips.teacher import version_for
import unittest,json
from pathlib import Path
from pin import ROOT

class PolicyTests(unittest.TestCase):
    def test_schedule(self):
        plan=json.loads((ROOT/'configs/production.json').read_text())
        verify=json.loads((ROOT/'configs/verification.json').read_text())
        self.assertEqual(plan['alpha'],ALPHA)
        self.assertEqual([version_for(i,refresh_interval(plan)) for i in (1,2,3,200,201,401,1005)],[0,0,0,0,200,400,1000])
        self.assertEqual([version_for(i,refresh_interval(verify)) for i in (1,2,3)],[0,0,2])
        with self.assertRaises(PermissionError):approved(ROOT/'runs/unapproved_test',plan)

    def test_persistent(self):
        x=json.loads((ROOT.parent/'tips_search_r1/runs/smoke_01/transactions/1.json').read_text())
        agent=json.loads((ROOT.parent/'tips_search_r1/runs/smoke_01/logs/agent_audit/step_agent_metrics.jsonl').read_text().splitlines()[0])
        events=[r['events'] for r in json.loads((ROOT.parent/'tips_search_r1/runs/smoke_01/turns/1.json').read_text())]
        annotate(x,events,agent)
        self.assertEqual(x['credited_segments'],24)
        self.assertTrue(0<=x['valid_query_ratio']<=1)
        hist=[]
        check_trend(hist,x)
        self.assertFalse(hist[-1])
        x['zero_search_fraction']=1.
        for _ in range(9):check_trend(hist,x)
        with self.assertRaisesRegex(RuntimeError,'zero_search'):check_trend(hist,x)
        x['zero_search_fraction']=0.
        x['answer_rate']=0.
        for _ in range(9):check_trend(hist,x)
        with self.assertRaisesRegex(RuntimeError,'answers_le'):check_trend(hist,x)
        x['delta']['abs_max']=20.
        hist=[]
        for _ in range(4):check_trend(hist,x)
        with self.assertRaisesRegex(RuntimeError,'information_outlier'):check_trend(hist,x)
