"""独立 Image-Goal 协议。只在 image-run 连接已启动的仿真和推理服务。"""
import hashlib
from importlib.util import find_spec
import math
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit

from .core import REPO, clone, files, read, save, verify_bundle

BENCHMARK = 'uavon-image-goal'
DEFAULTS = dict(base_url='http://127.0.0.1:8000/v1', airsim_host='127.0.0.1',
                airsim_port=30100, vehicle='Drone_1', decisions=100, ref_fov=None,
                alignment_budget=6, verification_budget=3, min_baseline_deg=25.0,
                sam_checkpoint=None, sam_device='cuda', tool_mode='json_schema')


def checksum(path):
    # SAM 权重可达数百 MB，流式读取。
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def configure(path):
    cfg = read(path)
    if not isinstance(cfg, dict) or cfg.get('schema') != 1 or cfg.get('benchmark') != BENCHMARK:
        raise ValueError('需要 schema=1、benchmark=uavon-image-goal')
    extra = set(cfg) - set(DEFAULTS) - {'schema', 'benchmark', 'scene', 'dataset', 'goal_image', 'model'}
    if extra or ('dataset' in cfg) == ('goal_image' in cfg):
        raise ValueError(f'只选 dataset 或 goal_image 之一，未知配置项 {sorted(extra)}')
    cfg = DEFAULTS | cfg
    if cfg['tool_mode'] not in ('json_schema', 'function_calling'):
        raise ValueError('tool_mode 仅支持 json_schema 或 function_calling')
    for key in ('scene', 'model', 'airsim_host', 'vehicle', 'base_url', 'sam_device'):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f'{key} 必须是非空字符串')
    url = urlsplit(cfg['base_url'])
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError('base_url 需要不含凭据和查询参数的 HTTP(S) 地址')
    for key in ('decisions', 'alignment_budget', 'verification_budget', 'airsim_port'):
        if type(cfg[key]) is not int or cfg[key] < 1 or (key == 'airsim_port' and cfg[key] > 65535):
            raise ValueError(f'{key} 必须是有效正整数')
    for key in ('min_baseline_deg', 'ref_fov'):
        x = cfg[key]
        if key == 'ref_fov' and x is None:
            continue
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 < x < 180:
            raise ValueError(f'{key} 需要在 0 和 180 度之间')
    for key in ('dataset', 'goal_image', 'sam_checkpoint'):
        if key not in cfg or (key == 'sam_checkpoint' and cfg[key] is None):
            continue
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f'{key} 应为文件路径')
        cfg[key] = str((path.resolve().parent / cfg[key]).resolve())
    return cfg


def verified_snapshot(root):
    receipt = read(root / 'portable-contract.json')
    if receipt['root'] != str(root) or receipt['benchmark'] != BENCHMARK:
        raise ValueError('不是本目录的 Image-Goal 实验')
    if files(root / 'frozen') != receipt['files']:
        raise ValueError('冻结源码或配置已被修改')
    for name, sha in receipt['inputs'].items():
        if checksum(name) != sha:
            raise ValueError('外部任务、图片或模型权重已被修改：' + name)
    return root / 'frozen'


def command(action, config, output):
    root = output.resolve() if output else None
    if action == 'image-run':
        if not root or config:
            raise ValueError('image-run 只接受 --output，使用已准备的目录')
        frozen = verified_snapshot(root)
        if REPO != frozen:
            os.execv(sys.executable, [sys.executable, '-B', str(frozen / 'scripts/experiment.py'),
                                      action, '--output', str(root)])
        sys.path.insert(0, str(frozen / 'src'))
        from lightning_vln.adapters.uavon.image_goal import run
        metrics = run(read(frozen / 'config.json'), root / 'results')
        save(root / 'results/summary.json', metrics)
        return metrics
    if not config or (action == 'image-prepare' and not root):
        raise ValueError('image-check 和 image-prepare 需要 --config，后者还要 --output')
    verify_bundle(REPO / 'src')
    cfg = configure(config)
    if cfg['sam_checkpoint']:
        missing = [name for name in ('torch', 'torchvision', 'segment_anything', 'cv2')
                   if find_spec(name) is None]
        if missing:
            raise ValueError('配置了 SAM 权重，但控制环境缺少 ' + ', '.join(missing))
    sys.path.insert(0, str(REPO / 'src'))
    from lightning_vln.adapters.uavon.image_goal import tasks, reference_jpeg
    rows = tasks(cfg)
    inputs = {cfg[key] for key in ('dataset', 'sam_checkpoint') if cfg.get(key)}
    for path in {row['goal_image'] for row in rows}:
        reference_jpeg(path)
        inputs.add(path)
    hashes = {name: checksum(name) for name in sorted(inputs)}
    result = dict(benchmark=BENCHMARK, expected=len(rows), scene=cfg['scene'], gpu_started=False,
                  tool_mode=cfg['tool_mode'],
                  opencv_available=find_spec('cv2') is not None,
                  segmentation='sam_vit_b' if cfg['sam_checkpoint'] else 'rgbd')
    if action == 'image-prepare':
        if any(root.is_relative_to(REPO / name) for name in ('src', 'scripts')):
            raise ValueError('不能在源码目录内准备实验')
        root.mkdir(parents=True, exist_ok=False)
        frozen = root / 'frozen'
        clone(REPO / 'src', frozen / 'src')
        clone(REPO / 'scripts/portable_experiments', frozen / 'scripts/portable_experiments')
        shutil.copyfile(REPO / 'scripts/experiment.py', frozen / 'scripts/experiment.py')
        save(frozen / 'config.json', cfg)
        save(root / 'portable-contract.json', dict(root=str(root), benchmark=BENCHMARK,
                                                  inputs=hashes, files=files(frozen)))
        result['prepared'] = str(root)
    return result
