"""从同一配置生成各对照组，离线逐任务比较真实飞行轨迹。"""
from math import dist, isclose, isfinite
from pathlib import Path
from statistics import mean
import sys

from .core import REPO, read, save
from .image_goal import WEIGHTS, configure, verified_snapshot


def generate_suite(config_path: Path, destination: Path) -> dict:
    """只生成待检查的配置。准备运行时再检查图片、权重和模型依赖。"""
    sys.path.insert(0, str(REPO / 'src'))
    from lightning_vln.core.image_goal.variants import VARIANTS

    config = configure(config_path, check_weights=False)
    if config['variant'] != 'full':
        raise ValueError('请以 full 配置为模板，以保留全部建图参数')
    root = destination.resolve()
    if (any(root.is_relative_to(REPO / name) for name in ('src', 'scripts'))
            or any((p / 'portable-contract.json').exists() for p in root.parents)):
        raise ValueError('不能在源码或已准备的实验目录内生成配置')
    root.mkdir(parents=True, exist_ok=False)
    experiments = {}
    for name in VARIANTS:
        path = root / 'configs' / (name + '.json')
        save(path, dict(config, variant=name))
        experiments[name] = dict(config=str(path), output=str(root / 'runs' / name))
    result = dict(gpu_started=False, experiments=experiments)
    save(root / 'suite.json', result)
    return result


def _run(root):
    from lightning_vln.adapters.uavon.image_goal import DISTANCE, PROTOCOL, tasks
    from lightning_vln.core.metrics import sampled_trajectory
    from lightning_vln.core.simulator import POSITION_TOLERANCE_M

    frozen = verified_snapshot(root)
    config = read(frozen / 'config.json')
    if config.get('variant') == 'stage1':
        raise ValueError('stage1 取景实验不参与 5 米配对比较，请使用 scripts/stage1_review.py')
    if 'dataset' not in config:
        raise ValueError('配对比较需要带起点与标注点的 dataset')
    receipt = read(root / 'portable-contract.json')
    results = root / 'results'
    summary = read(results / 'summary.json')
    rows = tasks(config)
    if (summary.get('variant', config['variant']) != config['variant']
            or summary['metric_protocol'] != PROTOCOL or summary['total_finished'] != len(rows)
            or len(list(results.glob('episode_*'))) != len(rows)):
        raise ValueError('评测协议不一致或未完成所有任务')
    episodes = {}
    for index, task in enumerate(rows):
        directory = results / f'episode_{index:04d}'
        episode = read(directory / 'summary.json')
        key = task['episode_id']
        if (episode['episode_id'] != key or episode['metric_protocol'] != PROTOCOL
                or episode.get('variant', config['variant']) != config['variant']
                or episode.get('decisions', 0) > config['decisions'] or episode['success_distance_m'] != DISTANCE):
            raise ValueError(f'任务 {key} 的实验身份、预算或评测阈值不一致')
        # 即使失败、碰撞或中途发生绕行，也保留全部真实采样的路径长度。
        samples = sampled_trajectory(directory)
        start = samples[0]['position_ned_m']
        length = samples[-1]['move_distance']
        if (dist(start, episode['start_position_ned_m']) > 1e-6
                or dist(samples[-1]['position_ned_m'], episode['position_ned_m']) > 1e-6
                or not isfinite(length) or not isclose(length, episode['sampled_path_length_m'], abs_tol=1e-6)):
            raise ValueError(f'任务 {key} 的评分记录与实际轨迹不符')
        drift = dist(start, task['position'])
        if drift > POSITION_TOLERANCE_M and not episode.get('spawn_collision'):
            raise ValueError(f'任务 {key} 实际出生位置超出仿真器允许偏差')
        episodes[key] = dict(start=start, drift_m=drift, flight_m=length, collision=episode['status'] == 'collision',
                             sr=episode['success'], osr=episode['oracle_success'],
                             spl=episode['spl'], ne_m=episode['ne_m'])
    # 同一份清单限定所有任务的 ID、出生姿态、照片与目标点。另比对各照片的实际内容。
    hashes = receipt['inputs']
    signature = dict(source={k: v for k, v in receipt['files'].items() if k != 'config.json'},
                     tasks=hashes[config['dataset']], images=[hashes[t['goal_image']] for t in rows],
                     settings={k: config.get(k) for k in ('scene', 'model', 'vehicle', 'decisions', 'tool_mode',
                                                       'scene_window', 'search_budget', 'alignment_budget', 'verification_budget', 'ref_fov')})
    weights = (config['mapping_backend'], *(hashes[config[k]] if config.get(k) else None for k in WEIGHTS))
    return config['variant'], signature, weights, episodes


def _overview(variant, episodes):
    def average(key):
        values = [row[key] for row in episodes.values()]
        return None if None in values else mean(values)

    return dict(variant=variant, sr=average('sr'), osr=average('osr'), spl=average('spl'),
                ne_m=average('ne_m'), collision_rate=average('collision'), mean_flight_m=average('flight_m'))


def compare_runs(baseline: Path, other: Path) -> dict:
    """按全量真实轨迹计算另一组减基准组的有符号差值，保留每个任务的实际起点偏差。"""
    sys.path.insert(0, str(REPO / 'src'))
    if baseline.resolve() == other.resolve():
        raise ValueError('需要两个不同的实验目录')
    a, first, weights_a, left = _run(baseline.resolve())
    b, second, weights_b, right = _run(other.resolve())
    if first != second or left.keys() != right.keys():
        raise ValueError('配对实验的源码、任务、参考图、场景、模型或预算不一致')
    if 'none' not in (weights_a[0], weights_b[0]) and weights_a != weights_b:
        raise ValueError('两个建图实验的后端或模型权重不一致')
    pairs = []
    for key, ref in left.items():
        row = right[key]
        pairs.append(dict(episode_id=key, baseline_flight_m=ref['flight_m'], other_flight_m=row['flight_m'],
                          additional_flight_m=row['flight_m'] - ref['flight_m'],
                          baseline_spawn_error_m=ref['drift_m'], other_spawn_error_m=row['drift_m'],
                          start_difference_m=dist(ref['start'], row['start'])))
    return dict(paired_episodes=len(pairs), baseline=_overview(a, left), other=_overview(b, right),
                mean_additional_flight_m=mean(p['additional_flight_m'] for p in pairs), episodes=pairs)


def report(args):
    """生成配置或离线复核。此入口不导入任何模型或启动仿真。"""
    if not args.output:
        raise ValueError('需要 --output')
    if args.action == 'image-suite':
        if not args.config:
            raise ValueError('image-suite 需要 --config')
        return generate_suite(args.config, args.output)
    if args.config:
        raise ValueError('复核已有实验不接受 --config')
    if args.action == 'image-compare':
        if not args.baseline:
            raise ValueError('image-compare 需要 --baseline')
        return compare_runs(args.baseline, args.output)
    sys.path.insert(0, str(REPO / 'src'))
    from lightning_vln.adapters.uavon.image_goal_metrics import review_results
    results = args.output.resolve() / 'results'
    if not (results / 'summary.json').is_file():
        raise ValueError('image-review 需要已结算的实验根目录')
    if read(results / 'summary.json').get('variant') == 'stage1':
        raise ValueError('stage1 只复核取景，请使用 scripts/stage1_review.py')
    review = review_results(results, args.labels)
    template = review.pop('template')
    if args.template:
        import json
        dest = args.template.resolve()
        if any((p / 'portable-contract.json').exists() for p in dest.parents):
            raise ValueError('请将人工复核文件保存在冻结实验目录之外')
        with dest.open('x', encoding='utf-8') as stream:
            json.dump(template, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        review['template_file'] = str(dest)
    return review
