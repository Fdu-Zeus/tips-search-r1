"""Re-extract non-text fields on the original host. Prints CSV to stdout."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / 'results/provenance'


def objects(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Source digest mismatch: '+path.name)
    return [json.loads(z) for z in data.splitlines() if z.strip()]


def parsed(root, keys, fixed):
    tr, events = [objects(root/k, keys[k]) for k in ('trajectories.jsonl','retrieval_events.jsonl')]
    idx = {r['source_id']: r for r in events}
    if len(idx) != 480 or len(events) != 480 or [x['source_id'] for x in tr] != fixed:
        raise ValueError('Expected the archived 480 ordered IDs and one event per ID')
    return [(m,idx[m['source_id']]) for m in tr]


def docs(event):
    return [(d['document']['id'], d['document']['contents']) for d in event['documents']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tips', type=Path, required=True)
    parser.add_argument('--a1', type=Path, required=True)
    args = parser.parse_args()
    fixed = json.loads((P/'eval480.json').read_text(encoding='utf8'))
    expected = json.loads((P/'run.json').read_text(encoding='utf8'))['evaluation']
    if len(set(fixed)) != 480:
        raise ValueError('Duplicate IDs')
    left, right = (parsed(getattr(args,k), expected[k], fixed) for k in ('tips','a1'))
    sys.stdout.reconfigure(encoding='utf-8', newline='')
    w = csv.writer(sys.stdout, lineterminator='\r\n')
    w.writerow('source_id tips_em a1_em tips_turns a1_turns tips_visible a1_visible tips_full a1_full same_query same_top3_ordered shared_top3'.split())
    for (t,u),(x,v) in zip(left,right):
        if not (t['source_id'] == x['source_id'] and t['search_calls'] == x['search_calls'] == 1
                and u['observation_token_cap'] == v['observation_token_cap'] == 512 and len(docs(u)) == len(docs(v)) == 3):
            raise ValueError('Protocol mismatch')
        w.writerow([t['source_id'], int(t['answer_score']), int(x['answer_score']), t['turns'], x['turns'],
                    int(u['visible_answer_string_coverage']), int(v['visible_answer_string_coverage']),
                    int(u['full_answer_string_coverage']), int(v['full_answer_string_coverage']),
                    int(u['query'] == v['query']), int(docs(u) == docs(v)), len(set(docs(u)) & set(docs(v)))])


if __name__ == '__main__':
    main()
