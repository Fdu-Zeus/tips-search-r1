"""Boundaries in compact response coordinates. Never infer observation spans from tags."""
import json
import os
from pathlib import Path
import numpy as np
import torch


class Trace:
    def __init__(self, n, pad, cap):
        self.rows = [[] for _ in range(n)]
        self.pad, self.cap = pad, cap
        self.tokens = [[] for _ in range(n)]
        self.actors = [[] for _ in range(n)]
        self.posts = 0

    def record(self, active, actions, contents, executed, generated, observed, raw, obs_lengths, empty, allowed):
        if allowed:
            self.posts += 1  # A1 posts even for an empty query list.
        j = 0
        for i, live in enumerate(active):
            if not live:
                continue
            a = generated[i][generated[i] != self.pad].tolist()
            o = [] if observed is None else observed[i][observed[i] != self.pad].tolist()
            start = len(self.tokens[i])
            self.tokens[i].extend(a + o)
            self.actors[i].extend([1]*len(a) + [0]*len(o))
            end = start + len(a)
            sent = bool(allowed and executed[i])
            if sent and not a:
                raise ValueError('retrieval without a model action')
            self.rows[i].append(dict(turn=len(self.rows[i]), start=start, end=end, after=end+len(o),
                action=actions[i] or 'invalid', http=sent, empty_query=sent and not contents[i].strip(),
                empty_result=sent and empty[i], observation_truncated=obs_lengths[i] > len(o),
                capped=int((raw[j] != self.pad).sum()) >= self.cap, allowed=allowed))
            j += 1
        if j != len(raw):
            raise ValueError('active batch mismatch')

    def attach(self, data):
        b = data.batch
        width = b['responses'].shape[1]
        if not width:
            raise ValueError('no tokens in batch')
        groups = np.empty(len(self.rows), dtype=object)
        for i, events in enumerate(self.rows):
            n = len(self.tokens[i])
            if n > width or n != int(b['attention_mask'][i,-width:].sum()):
                raise ValueError('response clipping or offset mismatch')
            if b['responses'][i,:n].tolist() != self.tokens[i]:
                raise ValueError('compacted tokens differ')
            if b['info_mask'][i,-width:].tolist() != self.actors[i]+[0]*(width-n):
                raise ValueError('actor mask mismatch')
            if int(data.non_tensor_batch['search_calls'][i]) != sum(e['http'] for e in events):
                raise ValueError('executed retrieval count differs')
            groups[i] = events
        data.non_tensor_batch['tips_events'] = groups
        data.meta_info['tips_posts'] = self.posts


def post(url, payload):
    import requests
    if url != 'http://127.0.0.1:18761/retrieve':
        raise ValueError('only isolated loopback retrieval allowed')
    try:
        r = requests.post(url, json=payload, timeout=(4,120), allow_redirects=False)
        r.raise_for_status()
        result = r.json()
        if len(result['result']) != len(payload['queries']):
            raise ValueError('incomplete retrieval')
        return result
    except Exception as exc:
        if os.getenv('TIPS_RUN'):
            with open(Path(os.environ['TIPS_RUN'])/'tool_failures.jsonl','a') as f:
                f.write(json.dumps(dict(error=type(exc).__name__,queries=len(payload['queries'])))+'\n')
        raise
