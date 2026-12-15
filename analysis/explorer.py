"""Build a portable, offline paired-outcome viewer. No remote scripts or text data."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'results'
stages = (335,670,1005)
ids = json.loads((D/'provenance/eval480.json').read_text(encoding='utf8'))
if len(ids) != 480 or not all(re.fullmatch('test_[0-9]+', i) for i in ids):
    raise ValueError('Unexpected question IDs')
records={}
for step in stages:
    folder = D if step==1005 else D/'milestones'/str(step)
    with (folder/'paired_480.csv').open(encoding='utf8', newline='') as f:
        rows=list(csv.DictReader(f))
    if [row['source_id'] for row in rows] != ids:
        raise ValueError('Question order')
    diag=folder/'eval_diagnostics.csv'
    flags=[[-1]*7 for _ in rows]
    if diag.is_file():
        with diag.open(encoding='utf8',newline='') as f:
            audit=list(csv.DictReader(f))
        if [row['source_id'] for row in audit] != ids:
            raise ValueError('Diagnostic ID order')
        flags=[[int(row[k]) for k in ('same_query','same_top3_ordered','shared_top3',
                 'tips_visible','a1_visible','tips_turns','a1_turns')] for row in audit]
    records[step]=[[row['source_id'],int(float(row['tips'])),int(float(row['a1'])),*flag,
                    int(row['tips_calls']),int(row['a1_calls'])] for row,flag in zip(rows,flags)]

page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NQ 480 · 逐题对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1250px;padding:40px 26px;color:#142d48;background:#f7f9fc;font:15px/1.6 Arial,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{border-top:4px solid #142d48;padding-top:18px;text-transform:uppercase;font:bold 12px Arial;letter-spacing:2px;color:#2355cc}
h1{margin:18px 0 4px}p{margin:4px 0 18px;color:#526984}nav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
select,button,input{font:inherit;border:1px solid #b7c7d9;border-radius:6px;padding:8px 12px;background:white;color:inherit;max-width:100%}
button{cursor:pointer}button[aria-pressed=true]{background:#183453;color:white;border-color:#183453}button:hover{border-color:#2456cb}
output{display:flex;gap:22px;flex-wrap:wrap;font-size:16px;padding:14px 0}strong{color:#2355cc}.a{color:#a9410e}.t{color:#2355cc}
.scroll{max-height:58vh;overflow:auto;border:1px solid #dbe5ef;border-radius:8px;background:white}table{border-collapse:collapse;width:100%;white-space:nowrap}
th,td{padding:9px 11px;text-align:center;border-bottom:1px solid #e3eaf2}th{position:sticky;top:0;background:#e6eef8;font-size:14px}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#f2f7fc}small{display:block;margin:16px 0;color:#526984}
@media(max-width:600px){body{padding:18px 14px;font-size:14px}h1{font-size:24px}td,th{padding:7px 10px}output{gap:11px}.scroll{max-height:51vh}}
#steps button{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;text-align:left;flex:1;min-width:210px;padding:11px 15px}
#steps button b{font-size:18px}#steps button span{font-size:14px}
th.series,td.series{font-size:13px;letter-spacing:1px}td.series{color:#485e75}
@media(max-width:720px){#steps button{min-width:30%;padding:7px;gap:0}#steps button b{font-size:14px}#steps button span{font-size:11px}}
</style>
<header>SEARCH-R1　 /　 TIPS　　 NQ · 480</header>
<h1>三个检查点中，哪些题的对错发生了变化？</h1>
<p>选择一个检查点比较 TIPS 与同一步的历史 GRPO。默认只看分歧题，切换检查点会保留当前筛选。</p>
<nav id="steps" aria-label="检查点"></nav>
<nav id="mode" aria-label="答题结果"></nav>
<nav>
<select id="q" aria-label="查询"><option value="">全部查询</option><option value="1">查询相同</option><option value="0">查询不同</option></select>
<select id="d" aria-label="文档"><option value="">全部文档</option><option value="1">文档和顺序相同</option><option value="0">文档或顺序不同</option></select>
<select id="c" aria-label="可见覆盖"><option value="">全部覆盖情况</option><option value="11">双方均覆盖</option><option value="00">双方均未覆盖</option><option value="10">仅 TIPS 覆盖</option><option value="01">仅 GRPO 覆盖</option></select>
<input id="id" type="search" aria-label="题号" placeholder="按题号查找" size="12"><button id="reset">重置</button>
</nav>
<output id="count" aria-live="polite"></output>
<div class="scroll" tabindex="0"><table><thead><tr><th>题号</th><th class="t">TIPS</th><th class="a">GRPO</th><th class="series">TIPS 三步</th><th class="series">GRPO 三步</th><th>检索次数</th><th>查询</th><th>有序 Top 3</th><th>共享文档</th><th>可见覆盖</th><th>交互轮数</th></tr></thead><tbody></tbody></table></div>
<small>三步按 335 → 670 → 1,005 排列，✓ 为正确，× 为答错。检索次数、可见覆盖与交互轮数按 TIPS / 历史 GRPO 排列。行内的 — 表示该项未提供。覆盖仅代表匹配到可接受的答案字符串，不能代替证据支持度。文档相同要求 ID、正文与顺序都一致。题号用于回查获授权的原始记录。此页不含题干、模型输出或文档。</small>
<script>
const all=DATA_HERE, el=id=>document.getElementById(id), types=['分歧题','全部题','仅 TIPS 正确','仅 GRPO 正确','共同答对','共同答错'];
const yn=b=>b?'是':'否', eq=b=>b?'相同':'不同', hit=b=>b?'对':'错';
let mode=0, step=1005;
const stages=[335,670,1005], lookup=new Map(all[1005].map((r,i)=>[r[0],i]));
function historyFor(id,m){return stages.map(s=>all[s][lookup.get(id)][m]?'✓':'×').join(' ')}
stages.forEach(s=>{
 let b=document.createElement('button'), rows=all[s];
 let tips=rows.reduce((n,r)=>n+r[1],0),a1=rows.reduce((n,r)=>n+r[2],0);
 b.innerHTML='<b>第 '+s+' 步</b><span>'+tips+' 对 / '+a1+' 对</span>';
 b.onclick=()=>{step=s;render()};el('steps').append(b)
});
types.forEach((name,i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>{mode=i;render()};el('mode').append(b)});
function match(id,v){return !el(id).value||el(id).value===String(v)}
function render(){
 const rows=all[step], diag=rows[0][3]!==-1;
 for (let id of ['q','d','c']) {el(id).disabled=!diag;if(!diag)el(id).value=''}
 Array.from(el('steps').children).forEach((b,i)=>b.setAttribute('aria-pressed',stages[i]===step));
 Array.from(el('mode').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===mode));
 const selected=rows.filter(([id,t,a,q,d,n,c,v])=>[t!==a,true,t&&!a,a&&!t,t&&a,!t&&!a][mode]&&match('q',q)&&match('d',d)&&match('c',''+c+v)&&id.includes(el('id').value.trim().toLowerCase()));
 const t=selected.reduce((s,x)=>s+x[1],0),a=selected.reduce((s,x)=>s+x[2],0);
 el('count').innerHTML='<b>选中 '+selected.length+' 题</b><b class="t">TIPS 答对 '+t+'</b><b class="a">GRPO 答对 '+a+'</b><b>净差 '+(t>a?'+':'')+(t-a)+' 题</b>';
 document.querySelector('tbody').innerHTML=selected.map(([id,t,a,q,d,n,c,v,k,j,ct,ca])=>'<tr><td>'+id+'</td><td class="t">'+hit(t)+'</td><td class="a">'+hit(a)+'</td><td class="series">'+historyFor(id,1)+'</td><td class="series">'+historyFor(id,2)+'</td><td>'+ct+' / '+ca+'</td>'+(diag?'<td>'+eq(q)+'</td><td>'+eq(d)+'</td><td>'+n+' / 3</td><td>'+yn(c)+' / '+yn(v)+'</td><td>'+k+' / '+j+'</td>':'<td colspan="5">—</td>')+'</tr>').join('')||'<tr><td colspan="11">没有符合条件的题目。</td></tr>';
 document.querySelector('.scroll').scrollTop=0;
}
const inputs=['q','d','c','id'].map(el);
inputs.forEach(e=>e.addEventListener('input',render));
el('reset').onclick=()=>{mode=0;step=1005;inputs.forEach(e=>e.value='');render()};render();
</script></html>"""
(ROOT/'docs/paired-explorer.html').write_bytes(page.replace('DATA_HERE', json.dumps(records, separators=(',',':'))).encode('utf8'))
