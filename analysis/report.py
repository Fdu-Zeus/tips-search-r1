"""Assemble a self-contained HTML report from the checked results and SVG figures.
Run figures.py, reproduce.py and diagnostics.py first. Print in Chrome at 100%, A4,
no margins or browser headers, with background graphics enabled.
"""
from pathlib import Path
import csv
import html
import json

here = Path(__file__).resolve().parent
docs = here.parent/'docs'
data = here.parent/'results'
def load(f):
    return json.loads(f.read_text(encoding='utf-8'))


s = load(here/'summary.json')
e = s['evaluation']
timeline = load(here/'history.json')
checkpoints = load(here/'milestones.json')
versions = load(data/'provenance'/'run.json')
weights = load(data/'provenance'/'weights_check.json')
if (e['both'], e['neither'], e['tips_only'], e['a1_only']) != (197, 244, 21, 18):
    raise ValueError('The narrative covers only the archived 1,005-step run.')
if not weights['verified_sha256'] or set(weights['sizes']) != set(versions['final']['export']['files']):
    raise ValueError('Export record mismatch')


def fig(key):
    return (docs/'figures'/(key+'.svg')).read_text(encoding='utf-8')


def table(header, body):
    def group(row, tag):
        return '<tr>'+''.join(f'<{tag}>{html.escape(str(a))}</{tag}>' for a in row)+'</tr>'
    return '<table><thead>'+group(header,'th')+'</thead><tbody>'+''.join(
        group(row,'td') for row in body)+'</tbody></table>'


def panel(title, body):
    return f'<aside><b>{title}</b><p>{body}</p></aside>'


def stats(items):
    return '<div class="stats">'+''.join(
        f'<div><strong>{n}</strong><span>{name}</span></div>' for n, name in items)+'</div>'


pages = []
def page(tag, title, desc, body, source):
    i = len(pages)+1
    pages.append(f'''<section class="page" id="p{i}"><header><span><i></i> SEARCH-R1　/　TIPS</span>
    <span>{tag}</span><span>v1.1 · 2026.12</span></header>
    <main><h1>{title}</h1><p class="lead">{desc}</p>{body}</main>
    <footer><span>{source}</span><b>{i:02}　/　10</b></footer></section>''')


css = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
:root{--ink:#142d48;--blue:#2355cc;--rust:#aa491f;--muted:#4d647b;--teal:#007568;--line:#d8e2ec}
body{color:var(--ink);background:#e6ecf2;margin:0;font:14.5px/1.68 Arial,"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
.page{background:white;padding:12.5mm 15.5mm 14mm;width:210mm;height:296.8mm;position:relative;break-after:page;margin:15px auto}
.page:last-child{break-after:auto}
header,footer{color:var(--muted);display:flex;justify-content:space-between;align-items:center;letter-spacing:1px;font:bold 11.5px/1.4 Arial,"Microsoft YaHei",sans-serif}
header{border-top:3px solid var(--ink);padding-top:13px}
header span:first-child{color:var(--blue)}
i{display:inline-block;width:16px;height:10px;vertical-align:middle;background:linear-gradient(115deg,var(--blue) 43%,white 43%,white 54%,var(--teal) 54%);margin-right:5px}
footer{bottom:10mm;left:15.5mm;right:15.5mm;position:absolute;border-top:1px solid var(--line);padding-top:10px;letter-spacing:.1px;font-weight:400}
footer b{color:var(--blue)}
h1{font-size:32px;letter-spacing:-.6px;line-height:1.28;margin:34px 0 10px;font-weight:800}
#p1 h1{font-size:48px;line-height:1.16;margin-top:39px;letter-spacing:-1px}
h1 em{font-size:31px;letter-spacing:0;font-style:normal;color:var(--blue)}
.lead{color:var(--muted);font-size:16px;line-height:1.65;margin:10px 0 20px}
h2{margin:21px 0 6px;font-size:18px;line-height:1.45;letter-spacing:.15px}
p{margin:5px 0 10px}
strong{color:var(--blue)}
small,.note{display:block;font-size:12.7px;line-height:1.62;color:var(--muted);margin:8px 0}
aside{padding:13px 17px;background:#edf4fe;border-left:3px solid var(--blue);margin:19px 0 0}
aside b{color:var(--blue);font-size:15px}aside p{margin:3px 0 0}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0}
.stats div{display:flex;flex-direction:column;border-top:1px solid var(--line);padding:13px 0 3px}
.stats strong{display:block;font:700 31px/1.25 Arial,sans-serif;letter-spacing:-.7px}
.stats div:nth-child(2) strong{color:var(--ink)}
.stats div:nth-child(3) strong{color:var(--teal)}
.stats span{font-size:13px;margin-top:4px;color:var(--muted)}
#p1 .stats div:nth-child(2) strong{color:var(--rust)}
#p1 .stats strong{font-size:39px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13.6px;line-height:1.52}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:7px 9px}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);background:#eff4fa;font-size:12.8px}
td:first-child{font-weight:600}
.txt td,.txt th{text-align:left}
.txt td:first-child{white-space:nowrap}
svg{display:block;width:100%;margin:15px 0 9px;height:auto}
.eq,pre{padding:15px 18px;margin:12px 0;background:#142d48;color:white;font:14px/1.74 Consolas,"Microsoft YaHei",monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.eq{font:18px/1.8 Cambria,Georgia,"Microsoft YaHei",serif}
.eq span{color:#92e6da}
code{font:13.1px/1.5 Consolas,monospace;color:var(--blue)}
.flow{display:flex;gap:5px;align-items:center;font-size:13.5px;font-weight:bold;margin:18px 0;color:var(--blue)}
.flow span{background:#edf4fe;padding:13px 6px;text-align:center;flex:1}
.flow span:nth-of-type(3){background:#e1f4ef;color:var(--teal)}
a{text-decoration:none;color:var(--blue)}
@media screen and (min-width:821px), print {
#p3,#p4,#p7,#p8,#p10{line-height:1.58}
#p3 th,#p3 td,#p4 th,#p4 td,#p7 th,#p7 td,#p8 th,#p8 td,#p10 th,#p10 td{padding:5.5px 8px}
#p7 h1,#p8 h1,#p10 h1{margin-top:27px}
#p7 h2,#p8 h2,#p10 h2{margin-top:15px}
#p7 svg{width:92%;margin:9px auto}
#p8 .stats{margin:13px 0}
#p10 pre{padding:10px 14px;line-height:1.5}
#p10 aside{margin-top:11px;padding:10px 14px}
#p10 .lead{margin-bottom:10px}
}
@media screen and (min-width:821px), print {
#p5,#p6{line-height:1.55}
#p5 th,#p5 td,#p6 th,#p6 td{padding:5px 7px}
#p5 h2,#p6 h2{margin-top:16px}
#p5 h1,#p6 h1{margin-top:27px}
#p6 svg{width:97%;margin:8px auto}
}
@media print{body{background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}.page{margin:0}}
@media screen and (max-width:820px){
.page{width:100%;height:auto;margin:8px 0;padding:24px 5%}header,footer{font-size:10px;letter-spacing:0;gap:5px}
footer{position:static;margin-top:30px}footer span{overflow-wrap:anywhere}footer b{white-space:nowrap}
h1,#p1 h1{font-size:28px}h1 em{font-size:22px}.stats{gap:6px}.stats strong,#p1 .stats strong{font-size:clamp(19px,5vw,30px)}
.stats span,small{font-size:12px}table{font-size:12px;display:block;overflow:auto}td,th{padding:6px;white-space:nowrap}.txt td:last-child{white-space:normal;min-width:180px}
.flow{flex-wrap:wrap;font-size:12px}.flow span{min-width:35%}.eq{font-size:16px}.lead{font-size:15px}svg{margin:18px auto}
}
"""

page('01　研究结论', 'Search-R1 + TIPS<br><em>逐轮信息奖励与检索信用分配</em>',
     '项目结题报告　·　Qwen2.5-3B Base　·　NQ 固定 480 题　·　1,005 步 GRPO',
     stats([('45.42%', 'TIPS　218 / 480'), ('44.79%', '历史 GRPO　215 / 480'), ('+0.625', 'EM 差值　·　百分点')]) +
     fig('paired') + '''
     <h2>多答对 3 题，现有证据不足以确认稳定收益</h2>
     <p>两次运行有 39 题的对错不同。逐题配对后，TIPS 独有正确 21 题，历史 GRPO 独有正确 18 题。精确双侧 McNemar 检验 p = 0.7493。上图的配对 bootstrap 区间跨过零，且只反映重抽题目的不确定性。</p>
     <h2>检索次数相同，答案字符串覆盖略低</h2>
     <p>末步评测中，两边 480 题都只检索一次，尽管预算允许两次。末步 TIPS 的可见检索内容在 324 题出现了参考答案字符串，历史 GRPO 为 326 题。当前评测没有显示多轮检索优势。</p>''' +
     panel('结论适用范围', '训练链条完整，过程信用进入了策略更新。历史对照只含单次运行，评分与检索环境仍有未核实项。没有同协议的未训练 Base 分数，无法估算相对 Base 的提升幅度。'),
     '数据　paired_480.csv　/　comparison.json　/　analysis/summary.json')

page('02　研究设计', '一次检索应该获得多少信用？',
    '同题五条轨迹可能全部答错。仅靠终局 EM，五条轨迹的组内优势都是零。这里用冻结模型衡量检索前后答案串的可预测性，再把差异分配给生成查询的动作。',
    '''<div class="flow"><span>当前可见状态</span>→<span>生成检索动作</span>→<span>工具反馈入上下文</span>→<span>Teacher 评分</span></div>
    <h2>01　估计当前状态下的答案势能</h2>
    <p>Teacher 初始为同源冻结 Base，每 200 次已提交更新换成当步 Actor 的快照，从下一步起使用。对每个带标签的参考别名逐 token 累加对数概率，按分词序列去重，跨别名取 log-sum-exp，不按长度归一。参考答案只用于训练打分。</p>
    <div class="eq">Φ(S) = log ∑<sub>y</sub> exp ( ∑<sub>j</sub> log p<sub>T</sub>(y<sub>j</sub> | S, y<sub>&lt;j</sub>) )<br>
    <span>d<sub>ik</sub> = α [ Φ(S<sub>ik</sub>) − Φ(S<sub>i,k−1</sub>) ]</span>　　 α = 0.015662371410197457</div>
    <p>状态包含问题、已生成的推理和查询，以及真正拼接到上下文的检索反馈。势能变化也会受查询文本、上下文截断与 Teacher 版本影响，不能将其全部解释为文档带来的贡献。</p>
    <h2>02　按问题和实际检索序号中心化</h2>
    <p>终局优势 z 由同题五条 EM 减均值、除以样本标准差加 10⁻⁶ 得到。对第 k 次检索，仅纳入同题实际执行了该次检索的轨迹。将 d 减去这组均值所得的 b 加到触发检索的完整动作段。过程项不再除以标准差或段长。</p>
    <div class="eq">b<sub>ik</sub> = d<sub>ik</sub> − mean<sub>同题、同轮</sub>(d)　　 <span>A<sub>it</sub> = M<sub>it</sub> [ z<sub>i</sub> + ∑<sub>k</sub> 1(t ∈ I<sub>ik</sub>) b<sub>ik</sub> ]</span></div>
    <p>答案段只接收终局优势。工具输出和填充位置的 M 为零。整轨核验另记录终止修正，增量求和后总回报等于 EM − αΦ(S₀)。同题共享的常量在标准化时抵消，这解释了按动作段注入信用的必要性。</p>''' +
    panel('算例　·　仅作说明', '若五条都答错，只有两条执行第二次搜索，原始势能差分别为 +3 和 −1，则该轮两个动作的信用分别为 +2α 和 −2α，约为 ±0.0313。其余三条不参与这一轮的均值。'),
    '实现　experiment/tips/{events, teacher, credit}.py　/　docs/method-and-audit.md')

page('03　实验协议', '批量、更新与评测口径',
    '保留 Search-R1 的多轮工具交互和 GRPO 终局优势，在相同策略梯度损失内加入按段信用。训练采样和最终贪心评测使用不同的生成策略。',
    table(['参数','正式训练','最终 NQ 评测'],[
      ('模型','Qwen2.5-3B Base 初始化','第 1,005 步 Actor'),
      ('问题与样本','每步 64 题，每题 5 条','固定 480 题，每题 1 条'),
      ('生成','温度 1，top-p 0.95','贪心，温度 0，top-p 1'),
      ('批量与种子','8 卡 × 20 微批 × 2，种子 42','批量 32，种子 42'),
      ('检索与观察','最多 2 次，top-3，512 token','相同预算和观察上限'),
      ('起始 / 上下文 / 生成上限','2,048 / 4,096 / 500','2,048 / 4,096 / 500')]) +
    '''<p>检索使用 E5-base-v2 和 Wiki18。每批执行一次 AdamW，峰值学习率 10⁻⁶，预热 286 步。PPO 裁剪 0.2，梯度范数裁剪上限 1，熵和 low_var_kl 系数各 0.001，搜索成本为零。实际更新按提交记录计数。</p>
    <h2>正式启动前的三项验证</h2>''' +
    table(['演练步','验证重点','Teacher','梯度范数','参数探针变化','工具梯度非零数'],[
     (1,'正式批量贯通',0,'0.72070','0',0),(2,'保存并刷新',0,'0.45272','3.73 × 10⁻⁹',0),
     (3,'独立进程恢复',2,'0.31735','7.45 × 10⁻⁹',0)]) +
    '''<p>演练覆盖 192 个不同提示和 960 条轨迹，临时每两步刷新，三项均通过。正式运行从官方 Base 重新初始化。首步使用零学习率，正式第 2–1,005 步的参数探针均发生变化。</p>
    <h2>如何确定一次正确回答</h2>
    <p>本次评分器联合解码有效提示和响应，要求至少两组完整的 &lt;answer&gt; 标签，取最后一组。将结果转小写、去除 ASCII 标点和英文冠词、折叠空白，与任一参考别名精确比较。复算时需要保留提示中的示例标签。</p>''' +
    panel('已对齐与仍未知的部分', '两边题号及顺序一致，记录中的生成、批量和预算参数一致。评分器存档副本的摘要相同。历史运行时究竟加载了哪份代码、索引与服务状态是否完全一致，现有记录无法独立证明。'),
    '证据　results/provenance/　/　comparison.json　/　experiment/vendor/verl/utils/reward_score/qa_em.py')

window_rows = [(f"{w['first']}–{w['last']}", f"{w['tips_em']:.2%}", f"{w['a1_em']:.2%}",
                f"{w['delta_pp']:+.3f}", f"{w['n']:,}") for w in timeline['windows']]
page('04　训练过程', '从采样轨迹到最终评测',
    '最终链条包含 64,320 个题目位置和 321,600 条轨迹。越过早期格式学习阶段后，训练 EM 在中后段缓慢上升，最后 100 步平均为 42.43%。',
    fig('training') +
    '<small>横轴为已提交步数，从第 50 步开始画完整窗口。蓝色实线为 TIPS，棕色虚线为历史 A1。相邻窗口重叠。</small>' +
    table(['训练窗口','TIPS EM','历史 GRPO','差值 / 百分点','每侧轨迹'],window_rows) +
    '''<p>第 335 步附近 TIPS 落后，后两个窗口小幅领先。两次训练的题目排列不同，1,005 步中有 946 步在同一步号没有共同题目，另外 59 步各仅重合一个题目 ID。这些窗口只描述训练趋势。</p>
    <h2>同一训练阶段，测量的是两类行为</h2>
    <p>训练每道题采样五次，温度为 1，汇总窗口中不同步的轨迹。固定题只在指定权重快照上进行一次贪心解码。下一页将三个检查点的结果按题号对齐，分别比较历史 GRPO，以及本次训练前后的变化。</p>''' +
    panel('为什么训练 42% 可以对应评测 45%？','训练的最后 100 步共答对 13,578 / 32,000 条轨迹。末步的贪心评测答对 218 / 480 题。题目、权重时点和解码方式共同变化，评测分数可以高于训练均值。'),
    '数据　history.csv　/　analysis/history.json　/　results/provenance/run.json')

def percent(n):
    # Round the exact fraction n/480 to two decimal percent places, half up.
    return f"{((int(n)*10000+240)//480)/100:.2f}%"


def metric_cell(step, method):
    row = checkpoints['by_step'][str(step)][method]
    return f"{row['correct_count']} · {percent(row['correct_count'])}"


def evaluation_row(step):
    e = checkpoints['by_step'][str(step)]
    low, high = e['paired_bootstrap_percentile_95_pp']
    return (f'{step:,}',metric_cell(step,'tips'),metric_cell(step,'a1'),f"{e['delta_pp']:+.3f}",
            f"{low:+.3f} 至 {high:+.3f}",f"{e['mcnemar_exact_two_sided']:.4f}")


def match_row(step):
    d = checkpoints['by_step'][str(step)]
    return (f'{step:,}',d['both'],d['neither'],d['tips_only'],d['a1_only'],f"{d['net_correct']:+d}")


def change_row(a,b):
    x = checkpoints['transitions']['tips'][f'{a}_to_{b}']
    return (f'{a:,} → {b:,}',x['retained_correct'],x['gained'],x['lost'],x['retained_wrong'],f"{x['net_correct']:+d}")


stages = [335,670,1005]
page('05　固定题评测', '三个进度点，同一批 480 题',
    '用已保存的第 335、670 步 Actor 权重补做固定题评测，沿用最后一步的题目与顺序、生成预算、评分器和检索协议。每个检查点都与同一步的历史 GRPO 逐题配对。',
    table(['步数','TIPS','历史 GRPO','差值','95% 区间','p 值'],[evaluation_row(k) for k in stages]) +
    '''<small>前两列结果是答对数与 EM。差值和区间的单位为百分点，正值表示 TIPS 较高。各步均使用精确双侧 McNemar 检验和按题配对 bootstrap 百分位区间，未做多重比较校正。</small>
    <h2>两个模型分歧在哪些题上</h2>''' +
    table(['步数','共同答对','共同答错','仅 TIPS 对','仅 GRPO 对','净差'],[match_row(k) for k in stages]) +
    '''<p>净差等于仅 TIPS 正确的题数减去仅历史 GRPO 正确的题数。三次比较反复使用同一批题目，彼此相关，不能把它们当成三次独立训练或合并成 1,440 道不同问题。</p>
    <h2>同一 TIPS 模型随训练推进的变化</h2>''' +
    table(['检查点变化','持续答对','由错转对','由对转错','持续答错','净变化'],[change_row(*t) for t in [(335,670),(670,1005),(335,1005)]]) +
    '''<p>第 335 步到末步，TIPS 从 174 题增至 218 题，净增 44 题，EM 上升 9.17 个百分点。“持续”只表示区间两端的对错相同，未假定中间状态。</p>''' +
    panel('如何复核中间结果', '两次补评都从原始训练分支读取已提交的权重，逐文件核对导出摘要，并核对优化器步号和固定题号。未追加优化器更新。三个检查点的对照表、逐题 CSV 和跨步转移统计均已入库。'),
    '数据　results/milestones/　/　results/paired_480.csv　/　analysis/milestones.json')

page('06　TIPS 的作用', '同样答错，检索动作仍能得到反馈',
    '每题有五条采样轨迹。它们全部答错或全部答对时，组内终局优势均为零。TIPS 还能依据检索带来的答案势能变化，给同一次检索的不同动作分配正负信用。',
    fig('groups') +
    table(['五条轨迹的终局','题组总数','有正负检索信用','占本行题组'],[
        ('全部答错','36,143','15,190','42.03%'),
        ('全部答对','17,740','4,616','26.02%'),
        ('终局同分合计','53,883','19,806','36.76%')]) +
    '''<p>同一批 TIPS 轨迹中，原有 10,437 个题组的终局对错不同。再加上 19,806 个终局同分但检索信用有正负区分的题组，共 30,243 组，覆盖率增加 30.79 个百分点。这一指标衡量训练中可获得区分信号的题组比例。</p>
    <h2>第 2 步的真实例子</h2>
    <p>这一组五条轨迹全错，其中两条执行了第二次检索。第二次检索带来的缩放增量分别为 −0.008234 和 +0.039804。减去同轮均值后，两个动作段得到方向相反的优势。</p>''' +
    table(['同题第二次检索','终局优势','缩放后增量','动作段实际优势'],[
        ('轨迹 A','0','−0.008234','−0.024019'),('轨迹 B','0','+0.039804','+0.024019')]) +
    panel('过程信用进入策略损失', '三步正式批量预检中，38,190 个记录有信用的策略位置中有 38,144 个位置对 log-prob 的损失梯度发生变化。300,003 个工具观察 token 的直接策略梯度均为零。推理只需 Actor，无需额外加载 Teacher。'),
    '数据　results/credit_groups.json　/　analysis/credit_groups.py　/　results/provenance/verification.json')

blocks = list(csv.DictReader((here/'teacher_blocks.csv').read_text(encoding='utf-8').splitlines()))
def block(b):
    return (f"{b['first']}–{b['last']}", b['teacher'], f"{float(b['em']):.2%}", f"{float(b['answers']):.2%}",
            f"{float(b['fraction_zero']):.3%}", f"{float(b['delta_mean']):.4f}", f"{float(b['grad_mean']):.3f}")


page('07　过程信号', '信用出现在哪些阶段？',
    '正式训练中，Teacher 版本随已提交步数更新。按策略 token 统计，有 5,198,450 / 24,892,487 个位置记录了非零中心化信用。信用幅度随训练变化明显。',
    fig('credit') + '<small>* Teacher 1,000 仅覆盖最后 5 步，其余每段 200 步。左图含浮点残差，右图计入零值。</small>' +
    table(['步数','Teacher','训练 EM','输出率','零搜索','平均 d','梯度范数'], [block(b) for b in blocks]) +
    '''<small>平均 d 是缩放后的逐次增量均值，尚未中心化。梯度列为各步梯度范数的均值。Teacher 改变后，势能评分的尺度也可能随之改变。</small>
    <h2>信号变弱与告警</h2>
    <p>第 201–400 步约 49.29% 的策略 token 带有非零信用，到第 601–800 步降至 6.56%。后者平均绝对信用约 0.00041。检索动作越相似，同题内可供中心化的差异可能越少。仅凭汇总数据还无法确定机制。</p>
    <p>共 10 次 <code>no_segment_credit</code> 告警，最长连续 2 步，未触发连续 10 步停机条件。事后以单步最大绝对信用不超过 10⁻¹² 筛查，有 24 步接近零，含旧监控阶段的 14 步。</p>''' +
    panel('如何判断稳定性', '全程梯度范数均值 0.709、峰值 4.609，缩放后信息增量绝对峰值 1.311。非零值计数可受舍入影响，结合信用幅度和策略梯度差探针，才能判断是否实际产生训练信号。'),
    '数据　steps.csv　/　analysis/teacher_blocks.csv　/　experiment/tips/limits.py')

page('08　逐题归因边界', '多答对的 3 题来自哪里？',
    '按两个模型返回的文档和参考答案字符串分组。组内差值能定位分歧发生的场景，但这些分组来自模型行为，无法单独确定查询、检索或作答能力的因果作用。',
    stats([('410 题', '查询字符串完全相同'), ('440 题', '前三篇文档与顺序相同'), ('39 题', '最终对错不同')]) +
    table(['比较口径','题数','TIPS 对','GRPO 对','仅 TIPS / 仅 GRPO','净差'],[
      ('查询相同',410,187,182,'18 / 13','+5'),('查询不同',70,31,33,'3 / 5','−2'),
      ('有序文档相同',440,203,198,'19 / 14','+5'),('有序文档不同',40,15,17,'2 / 4','−2')]) +
    '''<p>相同查询的 410 题全部返回相同有序文档。另有 30 题的查询不同，结果仍相同。两种划分重叠，净差不能重复相加。文档比对匹配 ID 和内容。450 题共享全部三篇，其中 10 题仅排序有别。</p>
    <h2>按可见的答案字符串覆盖分解</h2>''' +
    table(['可见覆盖','题数','TIPS 对','GRPO 对','仅 TIPS / 仅 GRPO','净差'],[
      ('双方均有',322,209,207,'17 / 15','+2'),('仅 TIPS 有',2,0,0,'0 / 0','0'),
      ('仅 GRPO 有',4,0,2,'0 / 2','−2'),('双方均无',152,9,6,'4 / 1','+3')]) +
    '''<p>以各模型自己的覆盖为分母，TIPS 在覆盖时答对 209/324（64.51%），未覆盖时答对 9/156（5.77%）。历史 GRPO 分别为 209/326（64.11%）和 6/154（3.90%）。覆盖时双方各答对 209 题，但题目集合略有不同。</p>
    <p>两边完整前三篇与模型可见反馈的覆盖标记逐题相同。这只说明当前的截断没有改变这个二值指标。答案串出现可能只是同名或偶然匹配，未出现也可能有同义表述。</p>''' +
    panel('不能从这组数据推出什么', '相同文档下净多答对 5 题，提示值得进一步检查作答环节。原始推理、上下文和模型本身仍可能不同。末步双方均未用满两次检索预算，也没有多轮优势的直接证据。'),
    '数据　eval_diagnostics.csv　/　paired_480.csv　/　analysis/diagnostics.json')

page('09　恢复与资源', '保留停机证据，避免重复计步',
    '从首步提交到末步提交历时约 72 小时 57 分，包含切换和停机。北京时间 12 月 15 日 18:53:51 提交最后一步，随后用导出的 Actor 完成固定题评测。',
    table(['计入区间','原提交前缀','首步提交 · 北京时间','末步提交 · 北京时间','起始偏移'],[
      ('1–100','1ea8276','12/12　17:56','12/13　02:40','0'),
      ('101–600','b28f359','12/13　03:13','12/14　08:29','6,400'),
      ('601–1,005','66b1930','12/14　11:44','12/15　18:53','38,400')]) +
    '''<h2>旧分支第 608 步发生了什么</h2>
    <p>旧分支的优化器已执行，参数探针变化，梯度范数为 0.609，日志有 515 个非零信用 token。但汇总仅取第 0 卡的梯度差，读数为零，引发一致性保护。以概率比 1 回放优势和掩码时，八卡变化位置分别为 0、14、14、62、103、76、93、83。回放说明单卡可能漏报，无法还原旧步的真实梯度。</p>
    <p>恢复使用完整的步 600 检查点，核对八个分片、Teacher 600 及数据偏移。新分支在更新前汇集全部 160 个微批次的探针。旧分支 601–608 的尝试保留作审计，全部排除在最终曲线外。</p>
    <h2>资源和性能边界</h2>''' +
    table(['监控项','正式批量预检','训练监控汇总'],[
     ('框架单卡预留显存峰值','15.23 GiB','15.80 GiB'),
     ('容器工作集采样峰值','200.92 GiB','206.60 GiB'),
     ('容器内存失败计数增量','0','0')]) +
    '''<p>训练环境提供 8 个 A100 虚拟设备，每个可用约 20 GiB。容器内存额度 256 GiB。预留显存未计入所有通信和驱动开销。汇总峰值可能包括切换前的尝试，采样也可能漏掉短暂峰值。</p>
    <p>恢复后共记录 985 轮生成，rank 2 与 3 分别有 365 和 362 次最后完成，合计 73.81%。两者平均每轮 21.6 和 22.1 秒，其余约 12.9–16.0 秒。负载不均仍然存在，现有数据不足以判定硬件根因。</p>''' +
    panel('局部优化验证与端到端速度', '280 次查询的串行与双进程检索结果一致，耗时约 2.27 秒和 1.40 秒。第 601、602 步记录的旧策略概率核对最大误差为 0。训练第 580–599 步均耗时 136.6 秒，最后 20 步为 388.1 秒，后者包含保存与导出，两段负载不同，不能据此宣称整体提速。'),
    '证据　performance.json　/　rank_summary.json　/　results/provenance/prior_stop_608.json')

page('10　归档与复核', '从最终分数追到原始运行',
    '本次归档保留最终链条的逐步汇总、三个进度点的逐题配对、三阶段实验源码，以及资源、快照和评分器的核验记录。原始训练环境继续保存大文件和文本轨迹。',
    '''<h2>全程与收尾阶段的行为</h2>''' +
    table(['指标','全程　321,600 条','最后 100 步　32,000 条'],[
      ('训练 EM','113,009 · 35.14%','13,578 · 42.43%'),
      ('有答案动作','303,356 · 94.33%','31,976 · 99.925%'),
      ('实际检索 0 / 1 / 2 次','11,438 / 307,687 / 2,475','2 / 31,981 / 17'),
      ('有效查询 / 实际检索','310,987 / 312,637','32,015 / 32,015'),
      ('工具失败 / 观察截断','0 / 51,823','0 / 5,305'),
      ('无效动作','36,830','51')]) +
    '''<p>末段未见持续零搜索或长期无答案，行为高度集中在一次检索。查询有效率只排除空串和占位符，答案输出率只反映产生答案动作，都不能代替 EM。</p>
    <h2>如何在本地复核</h2>
    <pre>python -B analysis/verify.py
python -B -m unittest discover -s tests -v
python -B experiment/snapshots.py
python -B experiment/check_cpu.py</pre>
    <p>前三条仅需 Python 3.11，最后一条另需 PyTorch 和 NumPy。统计基于已导出的得分和计数。重新训练或推理还需原环境、权重、数据与服务。</p>
    <h2>模型与检查点</h2>
    <p>核对了 23 个检查点的提交记录、八卡分片大小与优化器步号。最终推理导出 23 个文件，含 14 个权重分片，共 13,604,378,990 字节，逐文件 SHA-256 一致。</p>''' +
    panel('下一项最有价值的证据', '若继续研究，优先在同一运行环境、同一评分器和索引下评测 Base，并做仅开关过程信用的多种子对照。当前归档没有新增训练。历史对照与配对区间支持小幅正向点估计，尚不支持稳定增益的结论。') +
    '''<small>项目　<a href="https://github.com/Fdu-Zeus/tips-search-r1">github.com/Fdu-Zeus/tips-search-r1</a>　 /　参考资料见 experiment/THIRD_PARTY.md。</small>''',
    '归档　results/SHA256SUMS　/　results/provenance/run.json　/　experiment/history/')

output = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
output += '<title>Search-R1 + TIPS · 逐轮信息奖励与检索信用分配 | 结题报告</title><style>'+css+'</style><body>'
output += '\n'.join(pages)+'</body></html>\n'
(docs/'TIPS-Report.html').write_bytes(output.encode('utf-8'))
