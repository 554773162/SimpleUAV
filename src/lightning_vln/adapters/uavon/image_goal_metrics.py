"""从已有 Image-Goal 回合记录复核导航和实例绑定。人工标注只在离线汇总时读取。"""
from collections import Counter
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


def _scale_coverage(directions, fallbacks):
    """分母仅含实际记录的尺度估计与回退。跨回合先合并计数，再计算比例。"""
    estimated = sum(directions.values()) if directions is not None else 0
    unavailable = sum(fallbacks.values()) if fallbacks is not None else 0
    total = estimated + unavailable
    return dict(reference_scale_estimates=estimated if total else None,
                reference_scale_unavailable=unavailable if total else None,
                reference_scale_coverage=estimated / total if total else None)


def _scene_diagnostics(events, outcomes, mapped_frames):
    """共视取判读字段，动作取工具调用，抵达必须另有同轮的执行记录。"""
    calls = [(e['iteration'], e['call']) for e in events if e['event'] == 'scene']
    checks = [e for e in events if e['event'] == 'scene_evidence']
    evidence = checks or [dict(iteration=i, **call) for i, call in calls if 'scene_shared' in call]
    shared = [e for e in evidence if e.get('scene_shared') is True]
    scales = Counter(e['call']['relative_azimuth_and_scale'] for e in events
                     if e['event'] == 'layout' and e['call'].get('relative_azimuth_and_scale'))
    reports = [e for e in events if e['event'] == 'reference_scale']
    directions = Counter(e['direction'] for e in reports if e['status'] == 'estimated')
    fallbacks = Counter(e['reason'] for e in reports if e['status'] == 'unavailable')
    mapping = next((e for e in events if e['event'] == 'mapping_started'), {})
    alignment = next((e for e in events if e['event'] == 'alignment'), {})
    recovery = Counter(e['trigger'] for e in events
                       if e['event'] == 'recovery' and isinstance(e.get('trigger'), str))
    if not events and not mapped_frames:
        return None
    choices = Counter(call['action'] for _, call in calls)
    # 新版在尚未共视时也能主动转向。旧版只有脱困转向，不补报主动转向次数。
    scans = {i for i, call in calls if call['action'] == 'scan'}
    scan_enabled = bool(scans or reports or any(
        'ref_bbox' in item for e in events if e['event'] == 'layout'
        for item in e['call'].get('ref_elements', [])))
    actions = ('explore', 'match_view', 'align', 'unresolved') + (('scan',) if scan_enabled else ())
    kinds = [(e['iteration'], e['call']['action'], e['mark_kind']) for e in events
             if e['event'] == 'scene' and e.get('mark_kind')]
    chosen_kinds = Counter(kind for _, _, kind in kinds)
    reached_kinds = Counter(kind for i, action, kind in kinds if outcomes.get(i) == (action, 'reached'))
    selected = {(i, call['action']) for i, call in calls if call['action'] in ('explore', 'match_view')}
    arrivals = Counter(action for i, action in selected if outcomes.get(i) == (action, 'reached'))
    # 早期日志只有 scene_shared，缺少尺度和跨相机分布时不能补报零次。
    return dict(first_shared_iteration=shared[0]['iteration'] if shared else None,
                shared_frames=len(shared) if evidence else None,
                mapping_start_iteration=mapping.get('iteration'), mapped_frames=mapped_frames,
                replayed_frames=mapping.get('replayed_frames'),
                alignment_iteration=alignment.get('iteration'), alignment_fallback=alignment.get('fallback'),
                fragmented_frames=sum(e['fragmented'] is True for e in checks) if checks else None,
                scale_counts=dict(scales) if scales else None,
                reference_scale_directions=dict(directions) if reports else None,
                reference_scale_fallbacks=dict(fallbacks) if reports else None,
                **_scale_coverage(directions, fallbacks),
                choices={a: choices[a] for a in actions} if calls or checks else None,
                scan_turns=sum(outcomes.get(i) == ('scan', 'scan_turned') for i in scans)
                if outcomes and scan_enabled else None,
                arrivals={a: arrivals[a] for a in ('explore', 'match_view')} if outcomes and (calls or checks) else None,
                selected_mark_kinds=dict(chosen_kinds) if kinds or checks else None,
                reached_mark_kinds=dict(reached_kinds) if outcomes and (kinds or checks) else None,
                recovery_triggers=dict(recovery) if checks or recovery else None,
                recovery_turns=sum(v == ('recovery_turn', 'recovery_turned') for v in outcomes.values())
                if outcomes and (checks or recovery) else None,
                calibration_count=sum(e['event'] == 'calibration' for e in events) if events else None)


def _scene_totals(rows):
    scenes = [row['scene_diagnostics'] for row in rows if row.get('scene_diagnostics')]
    if not scenes:
        return None
    result = dict(episodes_with_shared=sum(s['first_shared_iteration'] is not None for s in scenes),
                  episodes_with_mapping=sum(s['mapping_start_iteration'] is not None for s in scenes),
                  episodes_with_alignment=sum(s['alignment_iteration'] is not None for s in scenes),
                  fallback_episodes=sum(s['alignment_fallback'] is True for s in scenes))
    for field in ('shared_frames', 'mapped_frames', 'replayed_frames', 'fragmented_frames',
                  'scan_turns', 'recovery_turns', 'calibration_count'):
        values = [s[field] for s in scenes if s.get(field) is not None]
        result[field] = sum(values) if values else None
    for field in ('choices', 'arrivals', 'recovery_triggers', 'scale_counts', 'selected_mark_kinds', 'reached_mark_kinds',
                  'reference_scale_directions', 'reference_scale_fallbacks'):
        values = [s[field] for s in scenes if s.get(field) is not None]
        counts = Counter()
        for value in values:
            counts.update(value)
        result[field] = dict(counts) if values else None
    result.update(_scale_coverage(result['reference_scale_directions'], result['reference_scale_fallbacks']))
    return result


def _trace(directory, summary):
    digest = sha256()
    decisions = actions = arrivals = 0
    travel = 0.
    outcomes, events = {}, []
    for step in _records(directory / 'decisions.jsonl', digest):
        decisions += 1
        action = (step['decision'] or {}).get('action')
        if 'iteration' in step and (step.get('execution') or {}).get('status'):
            outcomes[step['iteration']] = (action, step['execution']['status'])
        if action == 'observe':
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
        if event['event'] == 'calibration':
            # 只做次数统计，避免整回合保留每版地图的投影区域。
            events.append(dict(event='calibration'))
        elif event['event'] in ('layout', 'scene_evidence', 'scene', 'mapping_started', 'alignment', 'recovery',
                                'reference_scale'):
            events.append(event)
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
               scene_diagnostics=_scene_diagnostics(events, outcomes, summary.get('mapped_frames')),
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
    summary = episode_dir / 'summary.json'
    return _trace(episode_dir, json.loads(summary.read_bytes()) if summary.exists() else {})[0]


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
                   observe_actions=actions, decisions_logged=decisions, scene_diagnostics=_scene_totals(rows))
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
        row, bindings, digest = _trace(directory, summary)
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
