"""Check published group counts, examples and gradient probes without private rollouts."""
import csv
import json
import math
from pathlib import Path

if __package__:
    from .credit_groups import ALPHA, PRIMARY, SENSITIVITY, f32, require
else:
    from credit_groups import ALPHA, PRIMARY, SENSITIVITY, f32, require


D = Path(__file__).resolve().parents[1] / 'results'


def validate(record, steps, preflight):
    totals = record['cohorts']
    require(record['alpha'] == ALPHA and record['primary_threshold'] == PRIMARY
            and record['sensitivity_threshold'] == SENSITIVITY, 'unexpected parameters')
    all_groups, same, mixed = [totals[k] for k in ('all', 'uniform', 'mixed')]
    subsets = (('all', 'uniform', 'mixed'), ('uniform', 'all_wrong', 'all_correct'))
    versions = record['uniform_by_teacher']
    require(set(versions) == {str(i) for i in range(0, 1001, 200)}, 'teacher versions')
    for k in all_groups:
        for whole, left, right in subsets:
            require(totals[whole][k] == totals[left][k] + totals[right][k], 'partition: '+k)
        require(sum(row[k] for row in versions.values()) == same[k], 'teacher totals: '+k)
    for x in [*totals.values(), *versions.values()]:
        require(all(type(v) is int and v >= 0 for v in x.values()), 'invalid count')
        require(x['opposing'] <= x['opposing_sensitive'] <= x['with_peers'] <= x['with_search'] <= x['groups'], 'group bounds')
        require(max(x['opposing_k1'],x['opposing_k2']) <= x['opposing'] <= x['opposing_k1']+x['opposing_k2'], 'ordinal union')
        require(x['opposing_k2'] <= x['with_second_peers'] <= x['with_second_search'] <= x['with_search'], 'second search')
        require(x['tokens_above_primary'] <= x['nonzero_credit_tokens'] <= x['policy_tokens'], 'token bounds')
    require(len(steps) == record['steps'] == 1005, 'steps')
    require(record['trajectories'] == 320*len(steps) == all_groups['groups']*5, 'counts')
    require(totals['all_wrong']['correct_trajectories'] == 0 and
            totals['all_correct']['correct_trajectories'] == 5*totals['all_correct']['groups'], 'uniform EM')
    require(all_groups['correct_trajectories'] == sum(round(float(x['em_mean'])*320) for x in steps), 'correct')
    for k, column in [('queries','queries'), ('policy_tokens','policy_tokens'),
                      ('observation_tokens','obs_tokens'), ('nonzero_credit_tokens','affected_tokens')]:
        require(all_groups[k] == sum(int(x[column]) for x in steps), 'step totals: '+k)
    seen = set()
    for e in record['examples']:
        seen.add((e['em'], e['ordinal']))
        require(1 < e['step'] <= 1005 and 2 <= len(e['delta']) <= 5, 'example')
        mean = math.fsum(e['delta'])/len(e['delta'])
        require([f32(v-mean) for v in e['delta']] == e['credit'] == e['advantage'], 'example advantages')
        require(min(e['credit']) < -PRIMARY and max(e['credit']) > PRIMARY, 'opposing examples')
    expected = {(em,k) for em,name in [(0,'all_wrong'),(1,'all_correct')] for k in (1,2)
                if totals[name][f'opposing_k{k}'] > 0}
    require(seen == expected and len(seen) == len(record['examples']), 'wrong example coverage')
    require(preflight['passed'] and len(preflight['steps']) == 3, 'batch preflight')
    obs = sum(x['obs'] for x in preflight['steps'])
    covered = sum(x['alignment']['support'] for x in preflight['steps'])
    changed = sum(x['alignment']['changed'] for x in preflight['steps'])
    require((obs,covered,changed) == (300003,38190,38144), 'preflight gradient probe counts')
    require(all(x['tool_gradient_nonzero']==0 for x in preflight['steps']), 'tool gradient')
    tail = steps[600:]
    require(len(tail)==405 and sum(float(x['actor/tips_pg_change'])>1e-9 for x in tail)==395, 'cross-rank probes')
    n = all_groups['groups']
    em = mixed['groups']
    extra = same['opposing']
    require((n,em,extra)==(64320,10437,19806), 'reported groups')
    return n, em, extra


if __name__ == '__main__':
    with (D/'steps.csv').open(encoding='utf-8', newline='') as f:
        steps = list(csv.DictReader(f))
    n, em, extra = validate(json.loads((D/'credit_groups.json').read_text(encoding='utf-8')), steps,
                            json.loads((D/'provenance/verification.json').read_text(encoding='utf-8')))
    print(f'Group coverage within TIPS: {em}/{n} ({em/n:.2%}) + {extra} = {em+extra}/{n} ({(em+extra)/n:.2%})')
