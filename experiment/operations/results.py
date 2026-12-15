"""Read-only analysis of one TIPS run and the saved A1 evaluation. Never loads a model."""
import csv, json, math, os, sys, time
from collections import Counter
from pathlib import Path
from statistics import mean
from pin import ROOT, sha

OLD_RUN='search_a1_deterministic_step1005_budget2_20261009_a1_greedy_v1'
OLD=ROOT.parent/'search_agent_rl/results/route_a1_deterministic/a1'/OLD_RUN
KEYS=('budget','seed','generation','batch_size','max_prompt_length','max_start_length','max_obs_length')
GIB=2**30

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    tmp=path.with_suffix(path.suffix+'.writing')
    with tmp.open('w') as f:
        if isinstance(value,str):
            f.write(value)
        else:
            json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def table(path,rows):
    if not rows:return
    tmp=path.with_suffix('.writing')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def require(test,description):
    if not test:raise ValueError(description)

def evaldir(run):
    return ROOT/'evaluation'/('search_a1_deterministic_step1005_budget2_'+run.name)

def phase_stats(rows):
    n=sum(x['trajectories'] for x in rows)
    q=sum(x['queries'] for x in rows)
    policy=sum(x['policy_tokens'] for x in rows)
    def fraction(k):
        return sum(x[k] for x in rows)/n
    def weighted(key,stat):
        ns=sum(x[key]['count'] for x in rows)
        return sum(x[key]['count']*x[key].get(stat,0) for x in rows)/ns if ns else None
    return dict(first=rows[0]['step'],last=rows[-1]['step'],trajectories=n,
        em=weighted('em','mean'),answers=fraction('answer_count'),queries=q,calls=q/n,
        fraction_zero=sum(x['zero_search_fraction']*x['trajectories'] for x in rows)/n,
        valid=sum(x['valid_queries'] for x in rows)/q if q else None,posts=sum(x['posts'] for x in rows),
        delta_mean=weighted('delta','mean'),delta_abs_mean=weighted('delta','absolute_mean'),
        delta_max=max(x['delta'].get('abs_max',0) for x in rows),
        signal_fraction=sum(x['affected_tokens'] for x in rows)/policy,
        bonus_abs_mean=weighted('bonus','absolute_mean'),
        grad_mean=mean(x['actor']['actor/grad_norm'] for x in rows),
        grad_max=max(x['actor']['actor/grad_norm'] for x in rows),
        flagged_steps=sum(bool(x['alerts']) for x in rows),
        flags=dict(Counter(f for x in rows for f in x['alerts'])),
        teacher_versions=sorted({x['teacher']['version'] for x in rows}))

def flatten(x):
    r={k:x.get(k) for k in ('step','prompts','trajectories','queries','posts','queries_per_trajectory',
        'zero_search_fraction','valid_queries','valid_query_ratio','answer_count','answer_rate','invalid_actions',
        'empty_query_fraction','empty_result_fraction','incomplete_fraction','tool_failures','obs_clipped',
        'obs_tokens','policy_tokens','credited_segments','affected_tokens','alpha','teacher_wall_s','next_teacher',
        'export_s','checkpoint_s','checkpoint_bytes','stop_reason')}
    r['alerts']='|'.join(x['alerts'])
    for key in ['em','raw','delta','bonus','advantage']:
        for k in ['count','mean','min','max','variance','absolute_mean','abs_p95','abs_max']:
            r[key+'_'+k]=x[key].get(k)
    for n in range(3):r['search_'+str(n)]=x['search_distribution'].get(str(n),0)
    r.update({k:v for k,v in x['actor'].items()})
    r.update({'seconds_'+k:v for k,v in x['timings'].items()})
    r.update(teacher=x['teacher']['version'],teacher_sha=x['teacher']['source_sha'],
         teacher_reserved_gib=x['teacher']['peak']['reserved']/GIB)
    return r

def resources(run):
    maxima=Counter()
    early=last=None
    with (run/'resources.jsonl').open() as f:
        for l in f:
            if not l.endswith('\n'):continue
            x=json.loads(l)
            if early is None:early=x
            last=x
            for key in ('usage','working','rss','cache','shmem'):
                maxima[key+'_gib']=max(maxima[key+'_gib'],x[key]/GIB)
            maxima['cpu_cores']=max(maxima['cpu_cores'],x['cpu_cores'])
    if last:
        maxima['failcnt_change']=last['failcnt']-early['failcnt']
        maxima['sampling_seconds']=last['t']-early['t']
    for p in (run/'cuda').glob('*.json'):
        g=read(p)
        for k in ('allocated','reserved'):
            v='gpu_'+k+'_gib'
            maxima[v]=max(maxima[v],g['peak_'+k+'_bytes']/GIB)
    lineage=run/'provenance/lineage.json'
    if lineage.is_file():
        from tips.lineage import PARENT,FIRST,CHILD
        parent=resources(PARENT if run==CHILD else FIRST)
        for key,value in parent.items():
            if key in ('sampling_seconds','failcnt_change'):maxima[key]+=value
            else:maxima[key]=max(maxima[key],value)
    return dict(maxima)

def summarize(run,rows):
    if not rows:return {}
    path=run/'analysis'
    path.mkdir(exist_ok=True)
    summary=dict(through_step=rows[-1]['step'],all=phase_stats(rows),
                 blocks=[phase_stats(rows[i:i+50]) for i in range(0,len(rows),50)],
                 resources=resources(run))
    table(path/'steps.csv',[flatten(x) for x in rows])
    table(path/'windows.csv',summary['blocks'])
    write(path/'training.json',summary)
    return summary

def evaluation(folder):
    manifest=read(folder/'manifest.json')
    fixed=read(ROOT/'configs/eval480.json')
    require(len(fixed)==len(set(fixed))==480 and manifest['status']=='done' and
            manifest['same_480_source_ids']==fixed,'480 IDs or status')
    data=[json.loads(l) for l in (folder/'trajectories.jsonl').read_text().splitlines()]
    m=read(folder/'metrics.json')
    hits=sum(x['answer_score'] for x in data)
    q=sum(x['search_calls'] for x in data)
    require([x['source_id'] for x in data]==fixed and m['rows']==480 and
            all(x['answer_score'] in (0,1) and x['search_calls'] in (0,1,2) for x in data) and
            m['correct_count']==hits and m['answer_em']==hits/480 and m['avg_search_calls']==q/480
            and m['retrieval']['recorded_executed_query_count']==q,'incorrect trajectories or scores')
    return data,dict(run=manifest['run'],config={k:manifest.get(k) for k in KEYS},metrics=m,
             sha256={name:sha(folder/name) for name in ['manifest.json','trajectories.jsonl','metrics.json']})

def paired(new,old):
    pairs=[]
    for a,b in zip(new,old,strict=True):
        require(a['source_id']==b['source_id'],'pairing mismatch')
        pairs.append(dict(source_id=a['source_id'],tips=a['answer_score'],a1=b['answer_score'],
             difference=a['answer_score']-b['answer_score'],tips_calls=a['search_calls'],a1_calls=b['search_calls']))
    diff=Counter(p['difference'] for p in pairs)
    both=sum(p['tips']==p['a1']==1 for p in pairs)
    return pairs,dict(tips_only=diff[1],a1_only=diff[-1],both=both,neither=diff[0]-both,
                      delta_pp=100*(diff[1]-diff[-1])/len(pairs))

def pct(x):
    return '无检索' if x is None else f'{x:.2%}'

def compare(run,training):
    out=run/'analysis'
    original=read(run/'provenance/baseline.json')
    left,new=evaluation(evaldir(run))
    right,old=evaluation(OLD)
    require(old==original,'archived baseline changed')
    diff={k:[new['config'][k],old['config'][k]] for k in KEYS if new['config'][k]!=old['config'][k]}
    pairs,stats=paired(left,right)
    table(out/'paired_480.csv',pairs)
    write(out/'comparison.json',dict(tips=new,archived=old,paired=stats,config_differences=diff,
          sample_hash=sha(ROOT/'configs/eval480.json'),causal_inference=False))
    a=new['metrics']
    b=old['metrics']
    t=training['all']
    p=training['resources']
    scorer=read(run/'provenance/scorers.json')
    matched='当前归档副本与新评测的 qa_em.py 文件哈希一致。' if scorer['archived_copy_sha']==scorer['tips_sha'] else '归档中的 qa_em.py 与新评测代码存在差异。'
    protocol=('两份清单中的生成参数、种子、预算、批量及长度上限一致。' if not diff else
              '两份清单中的差异字段为 '+', '.join(diff)+'，详见 comparison.json。')
    blocks=['| 更新 | 训练 EM | 答案率 | 平均检索 | 零检索率 | 有效查询率 | 信用非零 token 比例 | 平均梯度范数 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for w in training['blocks']:
        blocks.append(f"| {w['first']}–{w['last']} | {pct(w['em'])} | {pct(w['answers'])} | {w['calls']:.3f} | {pct(w['fraction_zero'])} | {pct(w['valid'])} | {pct(w['signal_fraction'])} | {w['grad_mean']:.4f} |")
    write(out/'REPORT.md',f"""# Search-R1 + TIPS 训练与固定 NQ 评测

运行编号 {run.name}。从 Qwen2.5-3B Base 开始，共 1,005 次更新，每次 64 个训练问题，每题 5 条轨迹。α 固定为 0.015662371410197457。每 200 次更新后切换同源冻结教师。终局 EM 采用原 GRPO 处理，过程信用按题目和实际执行检索的次序在同组内中心化，仅进入相应模型动作段。

第 1–100 步来自 tips_grpo_b64_20261212_v1，101–600 步来自 tips_grpo_b64_20261213_c100。原运行的第 608 步已执行优化器更新，在仅取首卡的梯度检测中停训。旧 601–608 的记录均保留在原目录，不计入本条训练轨迹。续训从第 600 步检查点恢复，重走 601–608。自第 601 步起，监控汇总八卡的策略梯度变化并逐卡检查优化器计数。早期局部梯度探针与新监控的统计范围不同。各阶段原始记录见 provenance 下的 lineage.json 与 prior_lineage.json，资源峰值含历史尝试。第 101 步起优化了多轮概率计算、检索并发、语料读取与冻结教师缓存。

## 固定 480 题的结果

| 第 1,005 步 | 答对 | EM | 平均实际检索次数 | 零检索率 |
|---|---:|---:|---:|---:|
| TIPS | {a['correct_count']}/480 | {pct(a['answer_em'])} | {a['avg_search_calls']:.3f} | {pct(a['zero_search_rate'])} |
| 历史 A1 GRPO | {b['correct_count']}/480 | {pct(b['answer_em'])} | {b['avg_search_calls']:.3f} | {pct(b['zero_search_rate'])} |

按题号配对，TIPS 减历史 GRPO 为 {stats['delta_pp']:+.2f} 个百分点。两者都答对 {stats['both']} 题，仅 TIPS 答对 {stats['tips_only']} 题，仅历史 GRPO 答对 {stats['a1_only']} 题，均答错 {stats['neither']} 题。

两次评测的 480 个 source_id 及顺序一致。{protocol}{matched} 新评测使用 A1 的 EM 实现、固定贪心解码及检索预算 2。旧结果取自 {OLD_RUN} 的原始逐题分数。无法从历史评测清单独立确认当时实际执行的全部评分代码、检索服务与索引版本，也没有控制两次训练中的采样随机性。以上只描述这两次运行的差异，不能据此归因于 TIPS。另有口述的历史 47.92% 未与本次归档逐题结果对应，不参与配对计算。

## 全程训练表现

{t['trajectories']:,} 条训练轨迹的终局 EM 为 {pct(t['em'])}，输出答案的比例为 {pct(t['answers'])}，共实际检索 {t['queries']:,} 次。下表中的有效查询排除空白与约定的占位词，不衡量语义质量。过程信用非零占比以参与损失的模型 token 为分母。训练采用随机采样，不能与固定贪心评测直接比较。

"""+'\n'.join(blocks)+f"""

逐次告警涉及 {t['flagged_steps']} 次更新，明细见 steps.csv。梯度范数最大值 {t['grad_max']:.4g}，缩放后信息增量绝对值最大值 {t['delta_max']:.4g}。按进程记录的单卡 PyTorch 预留峰值 {p['gpu_reserved_gib']:.2f} GiB，容器采样的工作集峰值 {p['working_gib']:.2f} GiB。前者不包含所有驱动与通信开销，后者受共享缓存和采样间隔影响。

完整的逐题对照、按步统计、窗口统计及配置核对分别见 paired_480.csv、steps.csv、windows.csv 和 comparison.json。原始评测目录为 {evaldir(run).relative_to(ROOT)}。所有结果均使用最终检查点。
""")
    return stats
