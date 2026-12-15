"""Record original evaluation HTTP retrieval results without additional queries."""
import json,time
from collections import defaultdict
from diagnose_e3 import found
class RetrievalAudit:
    def __init__(self,manager,tokenizer,max_obs,path):
        self.manager=manager;self.tokenizer=tokenizer;self.max_obs=max_obs;self.path=path
        self.events=0;self.row_full=defaultdict(bool);self.row_visible=defaultdict(bool);self.last=[]
        orig_http=manager._batch_search;orig_execute=manager.execute_predictions
        def http(queries):
            started=time.monotonic();result=orig_http(queries)
            self.last=result['result'];self.latency=time.monotonic()-started
            return result
        def execute(predictions,pad_token,active_mask=None,do_search=True):
            actions,queries=manager.postprocess_predictions(predictions)
            self.last=[]
            result=orig_execute(predictions,pad_token,active_mask,do_search)
            if do_search:
                pos=0
                for idx,(action,q) in enumerate(zip(actions,queries)):
                    if action!='search':continue
                    docs_raw=self.last[pos];pos+=1
                    if active_mask is not None and not bool(active_mask[idx]):continue
                    sid=self.ids[idx];gold=self.golds[idx]
                    docs=[d['document'] for d in docs_raw]
                    full=found(docs,gold)
                    text='\n\n<information>'+manager._passages2string(docs_raw).strip()+'</information>\n\n'
                    visible=self.tokenizer.decode(self.tokenizer(text,add_special_tokens=False)['input_ids'][:self.max_obs])
                    hit=found([{'contents':visible}],gold)
                    self.row_full[sid]|=full;self.row_visible[sid]|=hit;self.events+=1
                    record={'source_id':sid,'query':q,'documents':docs_raw,'full_answer_string_coverage':full,
                        'visible_answer_string_coverage':hit,'observation_token_cap':self.max_obs,
                        'http_batch_latency_seconds':self.latency,'provenance':'original evaluation HTTP response, not replay'}
                    with self.path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            return result
        manager._batch_search=http;manager.execute_predictions=execute
    def set_batch(self,b):
        self.ids=[x['source_id'] for x in b.non_tensor_batch['extra_info']]
        self.golds=[list(x['ground_truth']['target']) for x in b.non_tensor_batch['reward_model']]
    def metrics(self,rows):
        searched=[r for r in rows if r['search_calls']>0]
        assert self.events==sum(r['search_calls'] for r in rows)
        n=len(searched);full=sum(self.row_full[r['source_id']] for r in searched)
        visible=sum(self.row_visible[r['source_id']] for r in searched)
        return {'recorded_executed_query_count':self.events,'searched_trajectory_count':n,
            'full_top3_answer_string_coverage_count':full,'visible_answer_string_coverage_count':visible,
            'full_top3_answer_string_coverage_rate_search':full/n if n else None,
            'visible_answer_string_coverage_rate_search':visible/n if n else None,
            'metric_definition':'Accepted-answer string coverage, not verified supporting evidence; no-search denominator reported as null.'}
