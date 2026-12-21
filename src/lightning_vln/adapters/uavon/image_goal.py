"""单场景纯图实验。出生位姿只给仿真器，标注点只给离线评分。"""
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from lightning_vln.adapters.uavon.evaluation import score_episode
from lightning_vln.adapters.uavon.image_goal_metrics import episode_diagnostics, navigation_metrics
from lightning_vln.core.image_goal.variants import STAGE1, method, transports
from lightning_vln.core.agent import Limits, hold_after_motion
from lightning_vln.core.geometry import vector
from lightning_vln.core.simulator import AirSimWorld, COLLISION_PROTOCOL, SPAWN_COLLISION_POLICY
from lightning_vln.core.vlm import VLM

PROTOCOL = 'uavon_image_goal_5m_v1'
STAGE1_PROTOCOL = 'uavon_stage1_viewpoint_v1'
DISTANCE = 5.0


def reference_jpeg(path):
    """只发送图像像素，避免 EXIF 位置、文件名或其他元数据进入模型。"""
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert('RGB')
    rgb.info.clear()
    buffer = BytesIO()
    rgb.save(buffer, format='JPEG', quality=95)
    return buffer.getvalue()


def tasks(config):
    if 'goal_image' in config:
        return [dict(episode_id='manual', goal_image=config['goal_image'])]
    dataset = Path(config['dataset'])
    rows = json.loads(dataset.read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Image-Goal 任务清单必须为非空列表')
    result, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or row.get('map_name') != config['scene']:
            raise ValueError('同一实验的所有任务必须与指定场景相同')
        eid = row.get('episode_id')
        if type(eid) not in (int, str) or not str(eid).strip() or str(eid) in seen:
            raise ValueError('任务 episode_id 为空或重复')
        seen.add(str(eid))
        if not isinstance(row.get('goal_image'), str) or not row['goal_image'].strip():
            raise ValueError('每个任务需要 goal_image 文件路径')
        start = row.get('start_pose')
        if not isinstance(start, dict):
            raise ValueError('任务需要 start_pose 对象')
        position = vector(start['start_position'], 3)
        q = vector(start['start_quaternionr'], 4)
        if np.linalg.norm(q) < 1e-12:
            raise ValueError('出生点四元数不能为零')
        task = dict(episode_id=str(eid), position=position, quaternion=q,
                    goal_image=str((dataset.parent / row['goal_image']).resolve()))
        if config.get('variant') == STAGE1:
            # 独立取景也接受无标注任务。同一份完整清单中的目标点和路径信息不参与取景。
            result.append(task)
            continue
        if not isinstance(row.get('info', {}), dict):
            raise ValueError('info 必须为对象')
        pose = np.asarray(row['pose'], dtype=float)
        if pose.shape not in ((3,), (1, 3)) or not np.isfinite(pose).all():
            raise ValueError('每个任务只接受一个三维目标标注点')
        distance = row.get('info', {}).get('geodesic_distance')
        if distance is not None and (type(distance) not in (float, int)
                                     or not np.isfinite(distance) or distance <= 0):
            raise ValueError('geodesic_distance 必须是有限正数')
        result.append(dict(task, pose=pose.tolist(), info={'geodesic_distance': distance}))
    return result


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def run(config, output):
    rows = tasks(config)
    output.mkdir(exist_ok=False)
    variant = config.get('variant', 'full')
    stage1 = variant == STAGE1
    if stage1:
        from lightning_vln.core.image_goal.stage1 import run_stage1 as navigate
        protocol = STAGE1_PROTOCOL
        limits = Limits(decisions=config['decisions'])
        search = config.get('stage1_search', 'v3')
        backend = 'none'
        options = {} if search == 'v3' else dict(search=search)
        flags = {k: config.get(k, False) for k in ('split_observation', 'scale_motion')}
        options.update({k: v for k, v in flags.items() if v})
    else:
        from lightning_vln.core.image_goal.agent import run_image_goal as navigate
        from lightning_vln.core.image_goal.mapping import sam_segmenter
        protocol = PROTOCOL
        limits = Limits(decisions=config['decisions'], stop_distance=DISTANCE)
        profile = method(variant)
        backend = config['mapping_backend'] if profile.mapping else 'none'
        segmenter = None
        if backend == 'sam_conceptgraphs':
            segmenter = sam_segmenter(config['sam_checkpoint'], device=config['sam_device'],
                                      clip_checkpoint=config.get('clip_checkpoint'))
        elif backend != 'rgbd' and profile.mapping:
            raise ValueError(f'未知建图后端 {backend}')
        options = dict(variant=variant, segmenter=segmenter, ref_fov=config['ref_fov'],
                       scene_window=config.get('scene_window', 20), search_budget=config.get('search_budget', 6),
                       alignment_budget=config['alignment_budget'], verification_budget=config['verification_budget'])
        if config.get('stage1_search') == 'investigation':
            options.update(stage1_search='investigation')
    mapping = dict(variant=variant, mapping_backend=backend,
                   transports=transports(variant, config.get('tool_mode', 'json_schema')),
                   appearance='none' if backend == 'none' else 'openclip_vit_h_14' if config.get('clip_checkpoint') else 'rgb_histogram')
    if stage1:
        mapping.update(stage1_search=search, **flags)
    elif 'stage1_search' in options:
        mapping.update(stage1_search=options['stage1_search'])
    world = AirSimWorld(config['airsim_host'], config['airsim_port'], config['vehicle'])
    results = []
    try:
        for i, task in enumerate(rows):
            episode = output / f'episode_{i:04d}'
            episode.mkdir()
            rgb = reference_jpeg(task['goal_image'])
            if 'position' in task:
                world.prepare(task['position'], task['quaternion'])
            else:
                world.prepare()
            _save(episode / 'initialization.json', world.last_prepare)
            model = VLM(config['base_url'], config['model'], episode / 'model.jsonl',
                        api_key=os.environ.get('IMAGE_GOAL_API_KEY', ''), max_tokens=2048,
                        image_goal_tool_mode=config.get('tool_mode', 'json_schema'))
            if stage1 or config.get('stage1_search') == 'investigation':
                (episode / 'reference.jpg').write_bytes(rgb)
            summary = navigate(world, model, rgb, episode, limits, **options)
            if world.collided():
                summary['status'] = 'collision'
                if stage1:
                    summary['alignment'] = None
            collision = world.collision_record()
            summary.update(**mapping, episode_id=task['episode_id'], metric_protocol=protocol,
                           tool_mode=model.image_goal_tool_mode,
                           collision_detection_protocol=COLLISION_PROTOCOL,
                           spawn_collision_policy=SPAWN_COLLISION_POLICY, collision=collision,
                           spawn_collision=collision['spawn_collision'], collision_phase=collision['collision_phase'])
            if not stage1:
                summary.update(episode_diagnostics(episode))
            if not stage1 and 'pose' in task:
                scores = score_episode(task, episode, summary, threshold=DISTANCE)
                scores.pop('diagnostic_15m', None)
                scores.update(metric_protocol=PROTOCOL, path_length_reference='image_task_spawn_geodesic')
                _save(episode / 'evaluation.json', scores)
                summary.update(scores)
            _save(episode / 'summary.json', summary)
            results.append(summary)
    finally:
        try:
            hold_after_motion(world)
        finally:
            world.close()
    metrics = dict(**mapping, metric_protocol=protocol, official_comparable=False,
                   total_finished=len(results), collisions=sum(r['status'] == 'collision' for r in results))
    if stage1:
        # 模型的对齐声明需要独立复核，不能直接作为成功率。
        metrics['declared_alignments'] = sum(r['status'] == 'aligned' for r in results)
    else:
        metrics.update(navigation_metrics(results))
    return metrics
