"""Observe live agent actions and original HTTP responses without changing the policy."""
import collections,json,re,statistics,time
import numpy as np
from route_a1_common import OUT,atomic
def normalize(s):
    import string
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def found(text,golds):
    text=' '+normalize(text)+' '
    return any(' '+normalize(g)+' ' in text for g in golds if normalize(g))
class AgentAudit:
    def __init__(self,manager,tokenizer,cap,directory):
        self.manager=manager;self.tokenizer=tokenizer;self.cap=cap;self.directory=directory
        directory.mkdir(parents=True,exist_ok=True)
        self.window=[];self.window_history=[];self.completed=[];self.last_raw=[]
        post=manager._postprocess_responses;http=manager._batch_search
        execute=manager.execute_predictions;process_obs=manager._process_next_obs
        update_rolling=manager._update_rolling_state
        def observe_post(responses):
            self.last_raw=tokenizer.batch_decode(responses,skip_special_tokens=True)
            return post(responses)
        def observe_http(queries):
            started=time.monotonic();result=http(queries)
            self.last_http={'queries':list(queries),'result':result['result'],'seconds':time.monotonic()-started}
            return result
        def observe_execute(predictions,pad_token,active_mask=None,do_search=True):
            actions,contents=manager.postprocess_predictions(predictions)
            self.last_http=None;self.pending={}
            result=execute(predictions,pad_token,active_mask,do_search)
            active=[i for i in range(len(predictions)) if active_mask is None or bool(active_mask[i])]
            raw=dict(zip(active,self.last_raw)) if len(active)==len(self.last_raw) else {}
            pos=0
            for i,(action,content) in enumerate(zip(actions,contents)):
                docset=None
                if action=='search' and do_search:
                    assert self.last_http is not None
                    assert self.last_http['queries'][pos]==content
                    docset=self.last_http['result'][pos];pos+=1
                if i not in active:continue
                executed=bool(do_search and result[3][i])
                action_record={'step':self.step,'trajectory_id':self.ids[i],'source_id':self.source_ids[i],
                    'action':action,'content':content,'search_executed':executed,
                    'processed_generation':predictions[i],'raw_model_generation':raw.get(i),
                    'provenance':'original active model generation before/after fixed upstream postprocessor'}
                self.write('action_events.jsonl',action_record)
                self.action_counts[action or 'invalid']+=1
                if action=='answer':
                    self.model_answer_correct[self.ids[i]] = any(normalize(content)==normalize(g) for g in self.golds[i])
                    self.model_answer_present[self.ids[i]] = True
                if not executed:continue
                assert action=='search' and docset is not None
                q=content.strip();tokens=len(tokenizer(q,add_special_tokens=False)['input_ids'])
                docs=[x['document'] for x in docset]
                full=any(found(x['contents'],self.golds[i]) for x in docs)
                event={'step':self.step,'trajectory_id':self.ids[i],'source_id':self.source_ids[i],
                    'query':q,'query_characters':len(q),'query_tokens':tokens,'query_words':len(q.split()),
                    'literal_query':q.lower()=='query','literal_and':q.lower()=='and','empty_query':not q,
                    'short_query':len(q.split())<3,'documents':docset,'full_top3_answer_string_hit':full,
                    'http_batch_latency_seconds':self.last_http['seconds'],'observation_cap_tokens':self.cap,
                    'provenance':'original live HTTP request and response, not replay'}
                self.pending[i]=event;self.events.append(event)
                self.full_hits[self.ids[i]]|=full
            if do_search and self.last_http is not None:assert pos==len(self.last_http['queries'])
            return result
        def observe_obs(observations):
            ids=process_obs(observations)
            for i,event in self.pending.items():
                actual=ids[i];actual=actual[actual!=tokenizer.pad_token_id]
                text=tokenizer.decode(actual)
                event['actual_visible_observation']=text
                event['visible_answer_string_hit']=found(text,self.golds[i])
                self.visible_hits[event['trajectory_id']]|=event['visible_answer_string_hit']
                self.write('retrieval_events.jsonl',event)
            self.pending={}
            return ids
        def observe_rolling(rollings,responses,observations):
            before=(rollings.batch['input_ids']!=tokenizer.pad_token_id).sum(-1)
            before=before+(responses!=tokenizer.pad_token_id).sum(-1)+(observations!=tokenizer.pad_token_id).sum(-1)
            result=update_rolling(rollings,responses,observations)
            after=result.batch['attention_mask'].sum(-1)
            dropped=(before-after).clamp(min=0)
            self.context_input_max_tokens=max(self.context_input_max_tokens,int(before.max()))
            self.context_update_count+=len(before)
            self.context_clip_count+=int((dropped>0).sum())
            self.context_tokens_clipped+=int(dropped.sum())
            return result
        manager._update_rolling_state=observe_rolling
        manager._postprocess_responses=observe_post;manager._batch_search=observe_http
        manager.execute_predictions=observe_execute;manager._process_next_obs=observe_obs
    def write(self,name,data):
        with (self.directory/name).open('a') as f:f.write(json.dumps(data,ensure_ascii=False)+'\n')
    def set_batch(self,batch,step):
        self.step=step
        self.source_ids=[x['source_id'] for x in batch.non_tensor_batch['extra_info']]
        self.golds=[list(x['ground_truth']['target']) for x in batch.non_tensor_batch['reward_model']]
        self.ids=[f'train:{step}:{i}:{sid}' for i,sid in enumerate(self.source_ids)]
        batch.non_tensor_batch['audit_trajectory_id']=np.array(self.ids,dtype=object)
        self.events=[];self.pending={};self.action_counts=collections.Counter()
        self.full_hits=collections.defaultdict(bool);self.visible_hits=collections.defaultdict(bool)
        self.model_answer_correct=collections.defaultdict(bool);self.model_answer_present=collections.defaultdict(bool)
        self.context_input_max_tokens=0;self.context_update_count=0;self.context_clip_count=0;self.context_tokens_clipped=0
    def finish_batch(self,batch,reward_tensor):
        scores=reward_tensor.sum(-1).detach().cpu().tolist()
        calls=[int(x) for x in batch.non_tensor_batch['search_calls']]
        ids=list(batch.non_tensor_batch['audit_trajectory_id'])
        assert len(ids)==len(set(ids)) and set(ids)==set(self.ids)
        assert len(self.events)==sum(calls),'live retrieval count disagrees with actual search_calls'
        assert all(x in (0,1) for x in scores),'A1 requires pure binary Answer EM'
        n=len(ids);distribution=collections.Counter(calls)
        full=sum(self.full_hits[x] for x in ids);visible=sum(self.visible_hits[x] for x in ids)
        full_correct=sum(s for x,s in zip(ids,scores) if self.full_hits[x])
        visible_correct=sum(s for x,s in zip(ids,scores) if self.visible_hits[x])
        genuine_visible_correct=sum(bool(self.model_answer_correct[x]) for x in ids if self.visible_hits[x])
        query_count=len(self.events)
        result={'step':self.step,'rows':n,'correct_count':sum(scores),'answer_em':sum(scores)/n,
            'search_calls':sum(calls),'searched_trajectories':n-distribution[0],'search_rate':1-distribution[0]/n,
            'zero_search_rate':distribution[0]/n,'one_search_rate':distribution[1]/n,'two_search_rate':distribution[2]/n,
            'avg_search_calls':sum(calls)/n,'avg_turns':sum(int(x) for x in batch.non_tensor_batch['turns'])/n,
            'search_distribution':dict(distribution),'action_counts':dict(self.action_counts),
            'query_count':query_count,'query_token_sum':sum(x['query_tokens'] for x in self.events),
            'query_word_sum':sum(x['query_words'] for x in self.events),
            'literal_query_count':sum(x['literal_query'] for x in self.events),
            'literal_and_count':sum(x['literal_and'] for x in self.events),
            'empty_query_count':sum(x['empty_query'] for x in self.events),
            'short_query_count':sum(x['short_query'] for x in self.events),
            'placeholder_or_empty_count':sum(x['literal_query'] or x['literal_and'] or x['empty_query'] for x in self.events),
            'full_top3_hit_calls':sum(x['full_top3_answer_string_hit'] for x in self.events),
            'visible_hit_calls':sum(x['visible_answer_string_hit'] for x in self.events),
            'observation_lost_hit_calls':sum(x['full_top3_answer_string_hit'] and not x['visible_answer_string_hit'] for x in self.events),
            'context_input_max_tokens':self.context_input_max_tokens,'context_update_count':self.context_update_count,
            'context_clip_count':self.context_clip_count,'context_tokens_clipped':self.context_tokens_clipped,
            'full_hit_trajectories':full,'visible_hit_trajectories':visible,
            'full_hit_correct_trajectories':full_correct,'visible_hit_correct_trajectories':visible_correct,
            'visible_hit_model_answer_correct_trajectories':genuine_visible_correct,
            'model_answer_correct_count':sum(bool(self.model_answer_correct[x]) for x in ids),
            'model_answer_present_trajectory_count':sum(bool(self.model_answer_present[x]) for x in ids),
            'upstream_score_correct_without_correct_model_action':sum(s for x,s in zip(ids,scores) if not self.model_answer_correct[x]),
            'answer_em_given_full_hit':full_correct/full if full else None,
            'answer_em_given_visible_hit':visible_correct/visible if visible else None,
            'metric_definition':'Accepted-answer string coverage is a lexical proxy, not verified evidence relevance.',
            'unique_prompt_ids':sorted(set(self.source_ids))}
        result['avg_query_tokens']=result['query_token_sum']/query_count if query_count else None
        result['placeholder_or_empty_rate']=result['placeholder_or_empty_count']/query_count if query_count else None
        self.write('step_agent_metrics.jsonl',result);self.window.append(result)
        atomic(self.directory/'latest_agent_status.json',result)
        if self.step%100==0:self.flush_window()
        return {'a1/search_rate':result['search_rate'],'a1/query_placeholder_or_empty_rate':result['placeholder_or_empty_rate'] or 0,
                'a1/live_query_count':query_count,'a1/top3_answer_string_hit_calls':result['full_top3_hit_calls']}
    def flush_window(self):
        if not self.window:return
        rs=self.window;n=sum(x['rows'] for x in rs);q=sum(x['query_count'] for x in rs)
        summary={'step_start':rs[0]['step'],'step_end':rs[-1]['step'],'rows':n,
            'search_rate':sum(x['searched_trajectories'] for x in rs)/n,
            'zero_search_rate':sum(x['zero_search_rate']*x['rows'] for x in rs)/n,
            'one_search_rate':sum(x['one_search_rate']*x['rows'] for x in rs)/n,
            'two_search_rate':sum(x['two_search_rate']*x['rows'] for x in rs)/n,
            'train_em':sum(x['correct_count'] for x in rs)/n,
            'avg_turns':sum(x['avg_turns']*x['rows'] for x in rs)/n,
            'query_count':q,'avg_query_tokens':sum(x['query_token_sum'] for x in rs)/q if q else None,
            'placeholder_or_empty_rate':sum(x['placeholder_or_empty_count'] for x in rs)/q if q else None,
            'invalid_action_count':sum(x['action_counts'].get('invalid',0) for x in rs),
            'invalid_action_rate':sum(x['action_counts'].get('invalid',0) for x in rs)/max(1,sum(sum(x['action_counts'].values()) for x in rs))}
        self.write('hundred_step_windows.jsonl',summary);self.window_history.append(summary)
        low=[x for x in self.window_history[-3:] if x['search_rate']<=.01]
        warnings=[]
        if len(low)==3:
            warning={'type':'search_collapse_warning','step':self.step,'last_three_window_rates':[x['search_rate'] for x in low],
                'action':'Record warning and continue controlled baseline; this warning never stops training.'}
            self.write('warnings.jsonl',warning);warnings.append(warning)
        atomic(self.directory/'audit_status.json',{'latest_window':summary,'warnings':warnings,'auto_stop_for_search_collapse':False})
        self.window=[]
