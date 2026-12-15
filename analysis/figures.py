"""Regenerate the report figures and historical windows using the standard library."""
import argparse
import csv
import json
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = ROOT / 'results'
FIG = ROOT / 'docs' / 'figures'
BLUE, ORANGE, TEAL = '#2355cc', '#b04d1c', '#007d72'
INK, DIM, RULE, FAINT = '#142d48', '#4e657c', '#d6e0eb', '#e8eff7'


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def rows(name):
    with (D / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def history():
    data, steps = rows('history.csv'), rows('steps.csv')
    run = read(D / 'provenance' / 'run.json')
    check(len(data) == len(steps) == 1005, 'series length')
    times = [datetime.fromisoformat(r['committed_utc']) for r in data]
    check(all(b > a for a, b in zip(times, times[1:])), 'commit times')
    for i, (row, step) in enumerate(zip(data, steps), 1):
        check(int(row['step']) == int(step['step']) == i, 'update order')
        check(0 <= int(row['same_step_shared_ids']) <= 64, 'prompt overlap')
        for side in ('tips', 'a1'):
            for key in ('correct', 'covered', 'answered', 'calls'):
                check(0 <= int(row[side+'_'+key]) <= (640 if key == 'calls' else 320), key)
        check(abs(int(row['tips_correct'])/320 - float(step['em_mean'])) < 1e-6, 'EM')
        check(row['tips_calls'] == step['queries'], 'search accounting')
        check(row['tips_answered'] == step['answer_count'], 'answer accounting')
    for stage in run['stages']:
        for key in ('first', 'last'):
            check(data[stage[key]-1]['committed_utc'] == stage[key+'_commit_utc'], 'time range')
    check([c['step'] for c in run['checkpoints']] == sorted(
        list(range(50, 1001, 50)) + [335, 670, 1005]), 'checkpoint schedule')
    check(all(c['shards'] == 8 for c in run['checkpoints']), 'shards')
    check(run['checkpoints'][-1]['manifest_sha256'] == run['final']['checkpoint_sha256'], 'final manifest')
    check(run['series'][-1]['sha256'] == run['evaluation']['a1']['trajectories.jsonl'], 'A1 identity')
    windows = []
    for end, n in [(335, 50), (670, 50), (1005, 50), (1005, 100)]:
        w = data[end-n:end]
        a, b = [sum(int(x[side+'_correct']) for x in w) for side in ('tips', 'a1')]
        windows.append(dict(first=end-n+1, last=end, n=320*n, tips=a, a1=b,
                            tips_em=a/(320*n), a1_em=b/(320*n), delta_pp=100*(a-b)/(320*n)))
    return data, dict(windows=windows, steps_without_shared_prompt_ids=sum(
        r['same_step_shared_ids'] == '0' for r in data),
        first_to_last_commit_s=(times[-1]-times[0]).total_seconds())


class Plot:
    def __init__(self, h, title):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {h}" role="img">',
            '<title>'+escape(title)+'</title>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(self, x, y, t, size=17, color=DIM, weight=400, align='start'):
        self.lines.append(f'<text x="{x:g}" y="{y:g}" fill="{color}" text-anchor="{align}" '
                          f'font-weight="{weight}" font-size="{size}">{escape(str(t))}</text>')

    def line(self, x, y, x2, y2, c=RULE, sw=1, style=''):
        self.lines.append(f'<path d="M{x:g},{y:g} L{x2:g},{y2:g}" stroke="{c}" stroke-width="{sw}" {style}/>')

    def rect(self, x, y, w, h, c, r=0):
        self.lines.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{c}"/>')

    def circle(self, x, y, radius, c):
        self.lines.append(f'<circle cx="{x:g}" cy="{y:g}" r="{radius}" fill="{c}"/>')

    def svg(self):
        return '\n'.join(self.lines + ['</g></svg>\n'])


def paired(summary):
    e = summary['evaluation']
    p = Plot(302, '逐题配对及 EM 差值的配对 bootstrap 95% 区间')
    p.text(20, 33, '同一批 480 题', 21, INK, 700)
    p.text(897, 33, '每格代表 1 题', 16, DIM, 400, 'end')
    groups = [('both', '共同答对', TEAL), ('tips_only', '仅 TIPS 正确', BLUE),
              ('a1_only', '仅 GRPO 正确', ORANGE), ('neither', '共同答错', '#cbd7e4')]
    offset = 0
    for i, (field, label, color) in enumerate(groups):
        for j in range(offset, offset+e[field]):
            p.rect(21+(j % 80)*11, 51+11*(j//80), 9, 9, color, 1.5)
        offset += e[field]
        x = [22, 243, 478, 724][i]
        p.rect(x, 136, 13, 13, color, 2)
        p.text(x+23, 149, f'{label}   {e[field]}', 18, INK, 600)
    p.line(20, 170, 900, 170)
    p.text(21, 201, 'EM 差值与 95% 区间', 19, INK, 700)
    p.text(899, 201, 'TIPS 减历史 GRPO   /   百分点', 16, DIM, 400, 'end')
    x = lambda v: 42+119*(v+3)
    lo, hi = e['paired_bootstrap_percentile_95_pp']
    p.line(x(-3), 246, x(4), 246)
    for n in range(-3, 5):
        p.line(x(n), 237 if n else 206, x(n), 260, DIM if not n else RULE)
        p.text(x(n), 282, ('+' if n > 0 else '')+str(n), 16, DIM, 400, 'middle')
    p.line(x(lo), 246, x(hi), 246, BLUE, 5)
    for v in (lo, hi, e['delta_pp']):
        p.line(x(v), 236, x(v), 256, BLUE, 3)
        p.text(x(v), 228, f'{v:+.3f}', 17, BLUE, 700, 'middle')
    p.circle(x(e['delta_pp']), 246, 9, BLUE)
    return p.svg()


def training(data):
    p = Plot(335, '两次训练的采样 EM，每个点为截至当前步的最近 50 步')
    p.text(18, 32, '训练 EM    /    最近 50 步', 21, INK, 700)
    p.line(565, 25, 607, 25, BLUE, 4)
    p.text(620, 31, 'TIPS', 18, BLUE, 700)
    p.line(710, 25, 752, 25, ORANGE, 4, 'stroke-dasharray="7 4"')
    p.text(764, 31, '历史 GRPO', 18, ORANGE, 700)
    x = lambda t: 66+817*(t-50)/955
    y = lambda v: 282-224*v/0.5
    for i in range(0, 51, 10):
        p.line(66, y(i/100), 883, y(i/100))
        p.text(55, y(i/100)+6, f'{i}%', 16, DIM, 400, 'end')
    for i in [50, 200, 400, 600, 800, 1005]:
        p.line(x(i), 59, x(i), 287, RULE, 1, 'stroke-dasharray="4 4"')
        p.text(x(i), 313, str(i), 16, DIM, 400, 'middle')
    for name, color, dash in [('a1', ORANGE, '7 4'), ('tips', BLUE, 'none')]:
        a = [int(r[name+'_correct'])/320 for r in data]
        pts = ' '.join(f'{x(i):.1f},{y(mean(a[i-50:i])):.2f}' for i in range(50, 1006))
        p.lines.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="3.5" stroke-linejoin="round" fill="none" stroke-dasharray="{dash}"/>')
    return p.svg()


def credit():
    blocks = list(csv.DictReader((HERE/'teacher_blocks.csv').read_text(encoding='utf-8').splitlines()))
    p = Plot(306, '各 Teacher 窗口中的非零信用 token 占比及平均绝对信用')
    for x, label in [(19,'Teacher'), (158,'非零信用 token 占比'), (561,'每个策略 token 的平均 |信用|')]:
        p.text(x, 33, label, 19, INK, 700)
    for i, b in enumerate(blocks):
        y = 58+41*i
        s, m = float(b['signal_fraction']), float(b['bonus_abs_mean'])
        p.text(21, y+16, b['teacher']+(' *' if i == 5 else ''), 18, INK, 700)
        for x, n, w, max_val, label, c in [(158,s,260,.5,f'{s:.2%}',BLUE),(561,m,219,.014,f'{m:.5f}',TEAL)]:
            p.rect(x, y, w, 17, FAINT, 2)
            p.rect(x, y, w*n/max_val, 17, c, 2)
            p.text(x+w+14, y+16, label, 18, c, 700)
    return p.svg()


def credit_cohorts():
    record = read(D/'credit_groups.json')
    c = record['cohorts']
    total, em, extra = c['all']['groups'], c['mixed']['groups'], c['uniform']['opposing']
    p = Plot(266, '同一批轨迹，可区分的题组从 16.23% 扩至 47.02%')
    p.text(21, 31, f'同一批 {total:,} 个训练题组', 21, INK, 700)
    p.text(898, 31, '每组 5 条轨迹', 17, DIM, 400, 'end')
    for x, label, count, color in [(22, '终局 EM 有差异', em, BLUE),
                                    (342, '同分组新增检索区分', extra, TEAL)]:
        p.rect(x, 53, 12, 12, color, 2)
        p.text(x+23, 66, f'{label}   {count:,}', 18, INK, 500)
    left, width = 176, 600
    for i in range(2):
        y = 96+64*i
        p.text(22, y+22, ('仅用终局 EM', '加入检索信用')[i], 18, INK, 600)
        p.rect(left, y, width, 31, FAINT)
        p.rect(left, y, width*em/total, 31, BLUE)
        if i:
            p.rect(left+width*em/total, y, width*extra/total, 31, TEAL)
        p.text(895, y+24, f'{(em+i*extra)/total:.2%}', 24, (BLUE, TEAL)[i], 700, 'end')
    for k in range(5):
        x = left+width*k/4
        p.text(x, 218, f'{k*25}%', 15, DIM, 400, 'middle')
    p.text(22, 253, '同分组中，若同一检索轮次既有信用高于 +10⁻⁶ 的动作，又有低于 −10⁻⁶ 的动作，计一次。', 16, DIM)
    return p.svg()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data, timeline = history()
    outputs = {FIG/'paired.svg': paired(read(HERE/'summary.json')),
               FIG/'training.svg': training(data), FIG/'credit.svg': credit(),
               FIG/'groups.svg': credit_cohorts(),
               HERE/'history.json': json.dumps(timeline, indent=2)+'\n'}
    for file, body in outputs.items():
        if args.check:
            check(file.read_text(encoding='utf-8') == body, str(file))
        else:
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(body.encode('utf-8'))
    print('OK: 1,005 steps, 23 checkpoint records, 4 windows, 4 figures')


if __name__ == '__main__':
    main()
