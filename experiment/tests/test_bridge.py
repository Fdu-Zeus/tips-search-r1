"""Read-only parent validation, guarded recovery and cross-rank telemetry."""
import sys,unittest
from unittest.mock import patch
from pin import ROOT,sha
from tips.lineage import PARENT,CUT,read,stopped_source,snapshot_config,CHILD,CK_SHA
from tips.limits import check_trend
from tips.rank_metrics import PRE,POST,merge,local,contrast_count
sys.path.insert(0,str(ROOT/'operations'))
import bridge,stage600
sys.path.pop(0)

class Safety(unittest.TestCase):
    def test_source(self):
        stopped_source()
        self.assertEqual(bridge.clean_boundary()['step'],600)
        files=stage600.expected(PARENT)
        self.assertEqual(files['checkpoints']['commit.json'],CK_SHA)
        self.assertEqual(len(files['checkpoints']),10)
        self.assertEqual(sum(k.endswith('.safetensors') for k in files['exports']),14)

    def test_tampered_counter(self):
        raw=bridge.read
        def changed(p):
            doc=raw(p)
            if p.name=='commit.json':doc['ranks'][1]['adam_steps']=[599]
            return doc
        with patch.object(bridge,'read',changed),self.assertRaises(ValueError):
            bridge.complete(PARENT,CUT)

    def test_source_pin(self):
        with patch.object(stage600,'CHECKPOINT','0'*64),self.assertRaises(ValueError):
            stage600.expected(PARENT)

    def test_snapshot_exception_scoped(self):
        self.assertEqual(snapshot_config(PARENT,600),sha(PARENT/'config.json'))
        self.assertEqual(snapshot_config(PARENT,800),sha(PARENT/'config.json'))

    def setUp(self):
        self.inputs={'actor/'+k:[0.]*20 for k in PRE}
        self.rows=[local(608,i,self.inputs,PRE) for i in range(8)]
    def test_nonzero_on_rank7(self):
        self.rows[7].update(tips_pg_change=.001,tips_changed_tokens_per_micro=1,changed=20,max_change=.004)
        out=merge(self.rows,PRE,608,True)
        self.assertAlmostEqual(out['actor/tips_pg_change'],.001/8)
        self.assertAlmostEqual(out['actor/tips_changed_tokens_per_micro'],.125)
    def test_global_zero(self):
        with self.assertRaisesRegex(RuntimeError,'global segment'):merge(self.rows,PRE,608,True)
        self.rows[2]['pg_clipfrac']=.01
        merge(self.rows,PRE,608,True)
    def test_duplicate_missing_nonfinite_and_bad_logp(self):
        for rows in [self.rows[1:],self.rows[:7]+[self.rows[1]],
                     self.rows[:7]+[dict(self.rows[7],old_abs_error=.11)],
                     self.rows[:7]+[dict(self.rows[7],old_abs_error=float('nan'))]]:
            with self.assertRaises(RuntimeError):merge(rows,PRE,608,False)
    def test_wrong_adam(self):
        metrics={'actor/'+k:1 for k in POST}
        metrics['actor/adam_step']=[608]
        after=[local(608,i,metrics,POST) for i in range(8)]
        merge(after,POST,608,False)
        after[6]['adam_step']=607
        with self.assertRaisesRegex(RuntimeError,'Adam'):merge(after,POST,608,False)
    def test_no_genuine_contrast(self):
        rows=[dict(uid='x',events=[dict(http=True,delta=.3)]) for i in range(5)]
        self.assertEqual(contrast_count(rows),0)
        merge(self.rows,PRE,608,False)
        record=read(PARENT/'transactions/608.json')
        record['contrast_groups']=0
        h=[]
        for _ in range(9):check_trend(h,record)
        with self.assertRaisesRegex(RuntimeError,'no_segment_credit'):check_trend(h,record)
        rows[-1]['events'][0]['delta']=.30000000000000004
        self.assertEqual(contrast_count(rows),1)
