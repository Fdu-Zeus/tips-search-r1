"""Evaluation coverage only. Pure functions from search_agent_rl/scripts/diagnose_e3.py lines 88-94."""
import re

def normalize(s):
    import string
    s=s.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def found(docs,golds):
    texts=[normalize(d.get('contents',d.get('text',''))) for d in docs]
    return any(' '+normalize(g)+' ' in ' '+t+' ' for g in golds if normalize(g) for t in texts)
