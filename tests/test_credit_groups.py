"""Small deterministic fixtures for equal-EM and multi-search credit accounting."""
import unittest
from analysis.credit_groups import ALPHA, examine, f32


def rollout(deltas, em=0):
    events, phi = [], [-30.]
    offset = 0
    for d, b in deltas:
        phi.append(phi[-1]+d/ALPHA)
        events.append(dict(start=offset,end=offset+2,after=offset+7,action='search',http=True,
                           outcome=0.,delta=ALPHA*(phi[-1]-phi[-2]),process_advantage=f32(b),advantage=f32(b)))
        offset += 7
    events.append(dict(start=offset,end=offset+1,after=offset+1,action='answer',http=False,
                       outcome=0.,process_advantage=0.,advantage=0.))
    return dict(events=events,phi=phi,em=em)


class GroupChecks(unittest.TestCase):
    def test_uniform_outcome_second_search(self):
        for em, name in [(0,'all_wrong'),(1,'all_correct')]:
            group=[rollout([(0.,0.),(.25,.25)],em),rollout([(0.,0.),(-.25,-.25)],em)]
            group.extend(rollout([],em) for _ in range(3))
            category, counts, samples=examine(group)
            self.assertEqual(category,name)
            self.assertEqual((counts['opposing'],counts['opposing_k1'],counts['opposing_k2']),(1,0,1))
            self.assertEqual(samples[2]['advantage'],[.25,-.25])
            self.assertEqual(counts['queries'],4)
            self.assertEqual(counts['observation_tokens'],20)

    def test_group_counted_once_at_two_ordinals(self):
        g=[rollout([(.25,.25),(.25,.25)]),rollout([(-.25,-.25),(-.25,-.25)])]
        _,counts,_=examine(g+[rollout([]) for _ in range(3)])
        self.assertEqual((counts['opposing'],counts['opposing_k1'],counts['opposing_k2']),(1,1,1))

    def test_small_values_and_single_search(self):
        d=1e-9
        g=[rollout([(d,d),(.25,0.)]),rollout([(-d,-d)])]
        _,counts,_=examine(g+[rollout([]) for _ in range(3)])
        self.assertEqual((counts['opposing'],counts['opposing_sensitive']),(0,1))
        self.assertEqual((counts['with_second_search'],counts['with_second_peers']),(1,0))

    def test_reject_credit_on_answer(self):
        g=[rollout([]) for _ in range(5)]
        g[0]['events'][0].update(process_advantage=.25,advantage=.25)
        with self.assertRaisesRegex(ValueError,'outside'):
            examine(g)


if __name__=='__main__':
    unittest.main()
