"""在固定实拍上对照起步探索或全局选图接口。默认只检查请求，--run 才调用模型。"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from zipfile import BadZipFile

from PIL import Image

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from lightning_vln.adapters.uavon.image_goal import reference_jpeg
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal import stage1, v1_request
from lightning_vln.core.image_goal.marks import render_marks
from lightning_vln.core.observations import load_observation
from lightning_vln.core.types import VIEWS
from lightning_vln.core.vlm import VLM


def _read(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def _one(rows, step, label):
    matched = [row for row in rows if row.get('iteration') == step]
    if len(matched) != 1:
        raise ValueError(f'第 {step} 轮必须有唯一的{label}记录')
    return matched[0]


def _history(decisions, step):
    # 仅从早于当前取景的真实执行结果重建，绝不串接上一轮离线回答。
    v1, v3 = [], []
    feedback = {'status': 'initial'}
    for i in range(max(0, step - Limits().history_turns), step):
        past = _one(decisions, i, '决策')
        action = past['decision'] or {}
        feedback = past['execution']
        name = action.get('action')
        status = feedback['status']
        v1.append(dict(action='explore' if name == 'move' else name,
                       reason=action.get('reason'), status=status))
        v3.append(dict(action='move' if name == 'explore' else name, direction=action.get('direction'),
                       status=status, translation_commanded=bool(feedback.get('control_commands'))))
    return v1, v3, feedback


def _observation(episode, positions, step):
    pos = _one(positions, step, '观测位置')['position_ned_m']
    obs = load_observation(episode, step, pos)
    if set(obs.views) != set(VIEWS):
        raise ValueError(f'第 {step} 轮需要完整四路画面')
    return obs


def _global_frame(episode, positions, trace, row, ref, obs, ids, current):
    """从旧版联合请求中找回实际参与比较的原图。只读取当时已有的观测。"""
    step = row['iteration']
    source = row['sources'].get('local', {})
    index, camera = source.get('iteration'), source.get('camera')
    if (set(row['sources']) != {'local'} or type(index) is not int or not 0 <= index <= step
            or camera not in VIEWS or row['previous_iteration'] != (step - 1 if step else None)):
        raise ValueError(f'第 {step} 轮的实拍来源无效')
    # 不能将后续的保留或本轮回答当作这次请求之前的局部观察。
    kept = None
    for event in trace[:trace.index(row)]:
        if event['phase'] not in ('local', 'handoff'):
            continue
        if event.get('direct_handoff'):
            kept = (event['iteration'], event['direct_handoff'])
        elif (event.get('choice') or '').startswith('KEEP('):
            kept = (event['iteration'], event['choice'][5:-1])
    if kept != (index, camera):
        raise ValueError(f'第 {step} 轮的局部实拍与保留记录不符')
    local = _observation(episode, positions, index)
    images = [('原始参考照片', ref), (f'local 实拍 第{index}轮 {camera}', local.views[camera].rgb)]
    options = [f'KEEP({name})' for name in obs.views]
    if step:
        previous = _observation(episode, positions, step - 1)
        for name, view in previous.views.items():
            images.append(('上轮实拍 ' + name, view.rgb))
            options.append(f'REUSE({name})')
    options.append('REVISIT(local)')
    joint = stage1._actions(ids) + options
    if row.get('purpose') or row['options'] != joint:
        raise ValueError(f'第 {step} 轮需使用包含全部选图选项的旧版联合请求')
    recent = [{k: turn[k] for k in ('action', 'direction', 'status', 'translation_commanded')}
              for turn in row['recent']]
    data = dict(phase='global', recent=recent, options=joint,
                mark_types={mark['waypoint_id']: mark['kind'] for mark in row['visible']})
    raw = [('当前相机 ' + name, view.rgb) for name, view in obs.views.items()]
    return dict(step=step, images=images + current, ids=ids, data=data,
                raw=images + raw, options=['CONTINUE', *options])


def _reference(episode, reference):
    if not ((episode / 'observations.zip').is_file() or (episode / 'observations').is_dir()):
        raise ValueError('缺少 observations.zip 或 observations/ 原始四路 RGB-D，只有日志无法回放')
    if reference is None and not (episode / 'reference.jpg').is_file():
        raise ValueError('缺少 reference.jpg，请用 --reference 指定任务原始参考图')
    if reference:
        ref = reference_jpeg(reference)
    else:
        path = episode / 'reference.jpg'
        with Image.open(path) as image:
            # 原运行已清理参考图，保持字节一致。替换成带元数据的原图时重新清理。
            ref = (path.read_bytes() if image.format == 'JPEG' and not image.getexif()
                   and not {'comment', 'xmp', 'icc_profile'} & image.info.keys() else reference_jpeg(path))
    return ref


def _load(episode, steps, reference, global_observation):
    ref = _reference(episode, reference)
    decisions = [] if global_observation else _read(episode / 'decisions.jsonl')
    positions = [r for r in _read(episode / 'trajectory.jsonl') if r['event'] == 'decision_observation']
    legacy = not (episode / 'stage1.jsonl').exists()
    if global_observation and legacy:
        raise ValueError('全局对照需要 stage1.jsonl')
    trace = _read(episode / ('tools.jsonl' if legacy else 'stage1.jsonl'))
    if global_observation:
        rows = [r for r in trace if r.get('phase') == 'global']
    else:
        rows = [r for r in trace if (r.get('event') == 'marks' if legacy else r.get('phase') == 'local')]
        # 交接版无可用航点时还可能在同一帧追加一次转向请求。
        if any('v1_response' in r for r in rows):
            rows = [r for r in rows if 'v1_response' in r]

    for step in steps:
        row = _one(rows, step, '全局请求' if global_observation else '局部 Mark')
        # 限定在首次共视或首次交接之前，此时原版也只输入五张图。
        if not global_observation and (row.get('match_steps') or any(
                r['iteration'] < step and
                (r.get('phase') in ('global', 'orbit', 'review') or
                 (r.get('event') == 'scene' and r['call']['scene_shared']))
                for r in trace)):
            raise ValueError(f'第 {step} 轮已有历史共视或观察阶段记录，仅支持起步阶段')
        obs = _observation(episode, positions, step)
        ids = [w['waypoint_id'] for w in row['visible']]
        if len(set(ids)) != len(ids) or not all(re.fullmatch(r'W[1-9][0-9]*', k) for k in ids):
            raise ValueError(f'第 {step} 轮存在重复或无效的 Mark 编号')
        current, shown = render_marks(obs, row['visible'])
        if [w['waypoint_id'] for w in shown] != ids:
            raise ValueError(f'第 {step} 轮无法重建原有 Mark，请核对照片、深度和位姿')
        if global_observation:
            yield _global_frame(episode, positions, trace, row, ref, obs, ids, current)
            continue
        v1, v3, feedback = _history(decisions, step)
        if not legacy and 'v1_response' in row:
            # 新实验将 V1 的历史与四阶段历史分开维护，保留真实的 V1 请求输入。
            v1 = [{k: turn[k] for k in ('action', 'reason', 'status')} for turn in row['recent']]
        images = [('原始参考照片', ref), *current]
        yield dict(step=step, images=images, ids=ids, v1=v1, v3=v3,
                   last_status=row.get('last_status', feedback['status']),
                   last_error=row.get('last_error', feedback.get('error')))


class _Preview:
    """使用真实提示和请求构造路径，只记录输入摘要，无网络传输。"""

    def __init__(self, mode):
        self.image_goal_tool_mode = mode

    def _query(self, messages, schema, parser, iteration, phase, prompt_version, *, functions=None):
        content = messages[1]['content']
        digest = sha256(json.dumps([messages, schema, functions], ensure_ascii=False).encode()).hexdigest()
        return dict(version=prompt_version, input=json.loads(content[0]['text']), request_sha256=digest)


def _ask(client, frame, case):
    step, images, ids = frame['step'], frame['images'], frame['ids']
    if case == 'joint':
        return stage1._ask_choice(client, step, frame['data'], images)
    if case == 'observation':
        return stage1.ask_observation(client, step, 'global', frame['raw'], frame['options'])
    if case == 'v3':
        return stage1.ask_local_v3(client, step, images, ids, frame['v3'])
    return v1_request.ask(client, step, images, ids, frame['v1'], frame['last_status'],
                          frame['last_error'], ablation=case)


def _investigation_replay(episode, output, steps, reference, run, base_url, model, tool_mode, decisions):
    """每帧从空调查状态开始。旧轨迹没有执行本次新选的动作，不能把下一帧当作其结果。"""
    from lightning_vln.core.image_goal.investigation import InvestigationPolicy

    ref = _reference(episode, reference)
    positions = [r for r in _read(episode / 'trajectory.jsonl') if r['event'] == 'decision_observation']
    limits = Limits(decisions=decisions)
    requests = []
    for step in steps:
        if step >= decisions:
            raise ValueError('实拍轮次超出决策预算，请用 --decisions 指定原预算')
        obs = _observation(episode, positions, step)
        requests.append(dict(iteration=step, remaining=decisions - step,
                             images={k: sha256(v.rgb).hexdigest() for k, v in obs.views.items()}))
    summary = dict(dry_run=not run, tool_mode=tool_mode, model=model, planned=len(steps),
                   case='investigation', independent_frames=True, reference_sha256=sha256(ref).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    (output / 'requests.json').write_text(json.dumps(dict(summary, requests=requests), indent=2))
    if run:
        with (output / 'results.jsonl').open('x', encoding='utf-8') as stream:
            for step in steps:
                directory = output / f'{step:04d}'
                directory.mkdir()
                client = VLM(base_url, model, directory / 'model.jsonl', api_key=os.getenv('IMAGE_GOAL_API_KEY', ''),
                             max_tokens=2048, image_goal_tool_mode=tool_mode)
                policy = InvestigationPolicy(client, ref, directory, limits)
                obs = _observation(episode, positions, step)
                result = policy.decide(stage1.History('', limits.history_turns), obs, step)
                row = dict(iteration=step, decision=asdict(result), requests=policy.requests, executed=False)
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
    return summary


def replay(episode, output, *, steps=None, reference=None, run=False,
           base_url=None, model=None, tool_mode=None, global_observation=False, investigation=False,
           decisions=Limits().decisions):
    if investigation and global_observation:
        raise ValueError('持续调查与旧全局选图须分别回放')
    if investigation and steps is None:
        steps = (0,)
    if steps is None:
        steps = (30, 31, 32) if global_observation else (7, 8)
    if tool_mode is None:
        tool_mode = 'json_schema' if global_observation or investigation else 'function_calling'
    if not steps or any(i < 0 for i in steps) or len(steps) != len(set(steps)):
        raise ValueError('回放轮次须为不重复的非负整数')
    if (output.resolve().is_relative_to(episode.resolve()) or
            any((p / 'portable-contract.json').exists() for p in output.resolve().parents)):
        raise ValueError('回放输出必须在原回合和已准备实验之外')
    if run:
        url = urlsplit(base_url or '')
        if (not model or url.scheme not in ('http', 'https') or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ValueError('--run 需要 --model 和不含凭据、查询参数的 --base-url')
    if investigation:
        return _investigation_replay(episode, output, steps, reference, run, base_url, model, tool_mode, decisions)
    preview = _Preview(tool_mode)
    requests, jobs = [], []
    cases = ('joint', 'observation') if global_observation else (*v1_request.ABLATIONS, 'v3')
    for frame in _load(episode, steps, reference, global_observation):
        missing = any(turn['action'] and turn.get('reason') is None for turn in frame.get('v1', []))
        for case in cases:
            images = frame['raw'] if case == 'observation' else frame['images']
            checksums = {caption: sha256(rgb).hexdigest() for caption, rgb in images}
            row = dict(iteration=frame['step'], case=case, images=checksums,
                       marks=[] if case == 'observation' else frame['ids'])
            if missing and case in ('v1', 'no_view', 'expanded_actions'):
                row['skipped'] = '没有原始历史 reason，无法复现该项。请使用 V1 探索日志。'
            else:
                row.update(_ask(preview, frame, case))
                jobs.append((frame, case))
            requests.append(row)
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(dry_run=not run, tool_mode=tool_mode, model=model, planned=len(jobs),
                   skipped=len(requests) - len(jobs))
    if summary['skipped']:
        summary['warning'] = '部分轮次缺少真实历史理由。已跳过依赖理由的条件，不能比较这些轮次保留与删除历史理由的差异。'
    (output / 'requests.json').write_text(json.dumps(dict(summary, requests=requests), ensure_ascii=False,
                                                     indent=2), encoding='utf-8')
    if run:
        client = VLM(base_url, model, output / 'model.jsonl', api_key=os.environ.get('IMAGE_GOAL_API_KEY', ''),
                     max_tokens=2048, image_goal_tool_mode=tool_mode)
        with (output / 'results.jsonl').open('x', encoding='utf-8') as stream:
            for frame, case in jobs:
                result = dict(iteration=frame['step'], case=case, response=_ask(client, frame, case))
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='原任务参考图，缺省读取回合中的 reference.jpg')
    parser.add_argument('--global-observation', action='store_true', help='对照旧版全局联合决策与原图独立选图')
    parser.add_argument('--investigation', action='store_true', help='逐帧独立构造调查与飞行方案，不执行动作')
    parser.add_argument('--decisions', type=int, default=Limits().decisions, help='持续调查原决策预算，默认 40')
    parser.add_argument('--steps', type=int, nargs='+', help='默认起步 7 8，全局 30 31 32')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    parser.add_argument('--tool-mode', choices=('function_calling', 'json_schema'),
                        help='默认起步 function_calling，全局 json_schema')
    try:
        print(json.dumps(replay(**vars(parser.parse_args())), ensure_ascii=False))
    except (ValueError, KeyError, OSError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
