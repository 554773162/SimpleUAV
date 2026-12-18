"""从已有 Image-Goal 回合记录复核导航和实例绑定。人工标注只在离线汇总时读取。"""
from hashlib import sha256
import json
import math
from pathlib import Path


def _records(path, digest):
    digest.update(path.name.encode())
    if path.is_file():
        with path.open('rb') as records:
            for line in records:
                digest.update(line)
                yield json.loads(line)


def _trace(directory):
    digest = sha256()
    decisions = actions = arrivals = 0
    travel = 0.
    for step in _records(directory / 'decisions.jsonl', digest):
        decisions += 1
        if (step['decision'] or {}).get('action') == 'observe':
            actions += 1
            execution = step['execution']
            arrivals += execution['status'] == 'reached'
            # 只计实际控制器记录的移动。中途受阻也可能产生航程。
            distance = execution.get('travel_m', 0.)
            if not math.isfinite(distance) or distance < 0:
                raise ValueError('观察航程必须是非负有限数')
            travel += distance

    bindings, candidates = [], []
    for event in _records(directory / 'tools.jsonl', digest):
        if event['event'] == 'binding':
            if not bindings:
                candidates = event['candidates']
            key = event['current_id']
        elif event['event'] == 'tool_result' and event.get('action') == 'defer' and bindings:
            key = None  # 导航阶段另行撤销，预算可能在下次识别前结束。
        else:
            continue
        bindings.append(dict(iteration=event['iteration'], current_id=key, correct=None))
    row = dict(decisions_logged=decisions, observe_actions=actions, observe_arrivals=arrivals,
               observe_travel_m=travel, initial_candidates=candidates,
               initial_id=bindings[0]['current_id'] if bindings else None,
               final_id=bindings[-1]['current_id'] if bindings else None,
               rebindings=sum(1 for _ in _switches(bindings)))
    return row, bindings, digest


def _switches(bindings):
    previous = None
    for binding in bindings:
        key = binding['current_id']
        if key is not None:
            if previous is not None and previous != key:
                yield binding
            previous = key


def episode_diagnostics(episode_dir: Path) -> dict:
    """无标注的回合日志计数，不接收评测输入。"""
    return _trace(episode_dir)[0]


def _validate(reviews, template):
    """只允许编辑 initially_missing 和各轮 correct，拒绝跨回合、跨运行套用 ID。"""
    for episode in reviews['episodes']:
        missing = episode['initially_missing']
        bindings = episode['bindings']
        if missing is not None and (type(missing) is not bool or not bindings):
            raise ValueError('initially_missing 仅对有绑定记录的回合有效，取布尔值或 null')
        if bindings and missing and bindings[0]['correct']:
            raise ValueError('首轮候选遗漏目标与首轮选择正确相矛盾')
        for binding in bindings:
            correct = binding['correct']
            if correct is not None and (type(correct) is not bool or (correct and binding['current_id'] is None)):
                raise ValueError('correct 需要布尔值或 null，未绑定时不能标为正确')
    clean = dict(reviews, episodes=[
        dict(e, initially_missing=None, bindings=[dict(b, correct=None) for b in e['bindings']])
        for e in reviews['episodes']
    ])
    if json.dumps(clean, sort_keys=True) != json.dumps(template, sort_keys=True):
        raise ValueError('复核文件与本次实验的回合、日志或绑定记录不一致')


def navigation_metrics(rows):
    decisions = sum(r['decisions_logged'] for r in rows)
    actions = sum(r['observe_actions'] for r in rows)
    metrics = dict(total_finished=len(rows), collision_rate=sum(r['status'] == 'collision' for r in rows) / len(rows),
                   observation_frequency=actions / decisions if decisions else None,
                   mean_observe_travel_m=sum(r['observe_travel_m'] for r in rows) / len(rows),
                   observe_actions=actions, decisions_logged=decisions)
    # 与在线汇总保持同一分母，缺失最短路径不以直线距离替代。
    if not any('success' in r for r in rows):
        return metrics
    for key, field in [('sr', 'success'), ('osr', 'oracle_success'), ('ne_m', 'ne_m'), ('spl', 'spl')]:
        values = [r.get(field) for r in rows]
        metrics[key] = None if None in values else sum(values) / len(values)
    return metrics


def _aggregate(rows, reviews):
    metrics = navigation_metrics(rows)
    counts = {name: [] for name in ('initial_id_accuracy', 'final_id_accuracy', 'correction_rate',
                                    'missed_target_recovery_rate', 'incorrect_rebinding_rate')}
    for episode in reviews['episodes']:
        bindings = episode['bindings']
        if not bindings:
            continue
        first, last = bindings[0]['correct'], bindings[-1]['correct']
        counts['initial_id_accuracy'].append(first)
        counts['final_id_accuracy'].append(last)
        if first is False:
            counts['correction_rate'].append(last)
        if episode['initially_missing'] is True:
            counts['missed_target_recovery_rate'].append(last)
        counts['incorrect_rebinding_rate'].extend(
            not b['correct'] for b in _switches(bindings) if b['correct'] is not None)
    metrics['denominators'] = {}
    for key, values in counts.items():
        known = [v for v in values if v is not None]
        metrics['denominators'][key] = len(known)
        metrics[key] = sum(known) / len(known) if known else None
    return metrics


def review_results(results_dir: Path, labels_path: Path | None = None) -> dict:
    """复用已结算的五米评分，导出空白模板或用外部人工复核结果统计。"""
    rows, episodes, seen = [], [], set()
    for directory in sorted(results_dir.glob('episode_*')):
        summary_data = (directory / 'summary.json').read_bytes()
        summary = json.loads(summary_data)
        eid = str(summary['episode_id'])
        if not eid.strip() or eid in seen:
            raise ValueError('实验回合编号为空或重复')
        seen.add(eid)
        row, bindings, digest = _trace(directory)
        if row['decisions_logged'] != summary.get('decisions', row['decisions_logged']):
            raise ValueError('决策记录与回合结算数量不一致')
        if row['final_id'] != summary.get('bound_instance_id', row['final_id']):
            raise ValueError('末次绑定与回合结算不一致')
        digest.update(summary_data)
        evaluation = directory / 'evaluation.json'
        scores = {}
        if evaluation.is_file():
            raw = evaluation.read_bytes()
            digest.update(raw)
            scores = json.loads(raw)
            if scores.get('success_distance_m') != 5 or scores.get('metric_protocol') != summary.get('metric_protocol'):
                raise ValueError('回合不符合 Image-Goal 五米评测协议')
        row.update(episode_id=eid, status=summary['status'], travel_m=summary.get('travel_m'))
        row.update({key: scores.get(key) for key in ('success', 'oracle_success', 'ne_m', 'spl', 'sampled_path_length_m')})
        rows.append(row)
        episodes.append(dict(episode_id=eid, trace_sha256=digest.hexdigest(),
                             initial_candidates=row['initial_candidates'], initially_missing=None, bindings=bindings))
    manifest = results_dir / 'summary.json'
    if not rows or (manifest.exists() and json.loads(manifest.read_bytes())['total_finished'] != len(rows)):
        raise ValueError('实验没有已结算的回合或回合数量与汇总不符')
    template = reviews = dict(episodes=episodes)
    if labels_path:
        reviews = json.loads(labels_path.read_bytes())
        try:
            _validate(reviews, template)
        except (KeyError, TypeError) as exc:
            raise ValueError('复核文件格式错误，请使用本次实验的模板') from exc
    return dict(rows=rows, template=template, metrics=_aggregate(rows, reviews))
