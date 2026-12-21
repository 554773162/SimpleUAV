"""独立 Image-Goal 协议。只在 image-run 连接已启动的仿真和推理服务。"""
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys
from urllib.parse import urlsplit

from .core import REPO, clone, files, read, save, verify_bundle

BENCHMARK = 'uavon-image-goal'
WEIGHTS = ('sam_checkpoint', 'clip_checkpoint')
COMMON = dict(variant='full', base_url='http://127.0.0.1:8000/v1', airsim_host='127.0.0.1',
              airsim_port=30100, vehicle='Drone_1', decisions=100, tool_mode='json_schema')
DEFAULTS = dict(COMMON, ref_fov=None, scene_window=20, search_budget=6, alignment_budget=6,
                verification_budget=3, sam_checkpoint=None, clip_checkpoint=None, sam_device='cuda')


def checksum(path):
    # 模型权重流式读取，避免将整个文件载入内存。
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def configure(path, *, check_weights=True):
    sys.path.insert(0, str(REPO / 'src'))
    from lightning_vln.core.image_goal.variants import STAGE1, method

    cfg = read(path)
    if not isinstance(cfg, dict) or cfg.get('schema') != 1 or cfg.get('benchmark') != BENCHMARK:
        raise ValueError('需要 schema=1、benchmark=uavon-image-goal')
    if 'min_baseline_deg' in cfg:
        raise ValueError('已取消按视角阈值强制侧看，请删除 min_baseline_deg 后重新准备实验')
    stage1 = cfg.get('variant') == STAGE1
    defaults = dict(COMMON, stage1_search='v3', split_observation=False, scale_motion=False) if stage1 else DEFAULTS
    if cfg.get('variant', 'full') == 'full' and cfg.get('stage1_search') == 'investigation':
        defaults = dict(DEFAULTS, stage1_search='investigation')
    fields = {'schema', 'benchmark', 'scene', 'dataset', 'goal_image', 'model', 'mapping_backend'}
    extra = set(cfg) - set(defaults) - fields
    if extra or ('dataset' in cfg) == ('goal_image' in cfg):
        raise ValueError(f'只选 dataset 或 goal_image 之一，未知配置项 {sorted(extra)}')
    cfg = defaults | cfg
    if stage1:
        if cfg['stage1_search'] not in ('v3', 'v1', 'v1_then_observe', 'investigation'):
            raise ValueError('stage1_search 仅支持 v3、v1、v1_then_observe 或 investigation')
        for name in ('split_observation', 'scale_motion'):
            if type(cfg[name]) is not bool or (cfg[name] and cfg['stage1_search'] in ('v1', 'investigation')):
                raise ValueError(f'{name} 必须是布尔值，只有 v3 和 v1_then_observe 可以启用')
        if cfg.setdefault('mapping_backend', 'none') != 'none':
            raise ValueError('stage1 仅接受 mapping_backend=none')
    elif not method(cfg['variant']).mapping:
        cfg.update(mapping_backend='none', sam_checkpoint=None, clip_checkpoint=None)
    else:
        cfg.setdefault('mapping_backend', 'sam_conceptgraphs' if cfg['sam_checkpoint'] is not None else 'rgbd')
        if cfg['mapping_backend'] == 'sam_conceptgraphs':
            if cfg['sam_checkpoint'] is None:
                raise ValueError('sam_conceptgraphs 需要本地 sam_checkpoint 文件')
        elif cfg['mapping_backend'] == 'rgbd':
            if any(cfg[key] is not None for key in WEIGHTS):
                raise ValueError('rgbd 对照不读取权重。使用 sam_checkpoint 或 clip_checkpoint 请选 sam_conceptgraphs')
        else:
            raise ValueError('mapping_backend 仅支持 sam_conceptgraphs 或 rgbd')
    if cfg['tool_mode'] not in ('json_schema', 'function_calling'):
        raise ValueError('tool_mode 仅支持 json_schema 或 function_calling')
    strings = ('scene', 'model', 'airsim_host', 'vehicle', 'base_url')
    integers = ('decisions', 'airsim_port')
    if not stage1:
        strings += ('sam_device',)
        integers += ('scene_window', 'search_budget', 'alignment_budget', 'verification_budget')
    for key in strings:
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f'{key} 必须是非空字符串')
    url = urlsplit(cfg['base_url'])
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError('base_url 需要不含凭据和查询参数的 HTTP(S) 地址')
    for key in integers:
        if type(cfg[key]) is not int or cfg[key] < 1 or (key == 'airsim_port' and cfg[key] > 65535):
            raise ValueError(f'{key} 必须是有效正整数')
    fov = cfg.get('ref_fov')
    if fov is not None and (type(fov) not in (int, float) or not 0 < fov < 180):
        raise ValueError('ref_fov 需要在 0 和 180 度之间')
    for key in ('dataset', 'goal_image', *WEIGHTS):
        if key not in cfg or (key in WEIGHTS and cfg[key] is None):
            continue
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f'{key} 应为文件路径')
        resolved = (path.resolve().parent / cfg[key]).resolve()
        if check_weights and key in WEIGHTS and not resolved.is_file():
            raise ValueError(f'{key} 需要已存在的本地权重文件：{resolved}')
        cfg[key] = str(resolved)
    return cfg


def verified_snapshot(root):
    receipt = read(root / 'portable-contract.json')
    if receipt['root'] != str(root) or receipt['benchmark'] != BENCHMARK:
        raise ValueError('不是本目录的 Image-Goal 实验')
    if files(root / 'frozen') != receipt['files']:
        raise ValueError('冻结源码或配置已被修改')
    for name, sha in receipt['inputs'].items():
        if not Path(name).is_file() or checksum(name) != sha:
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
    if cfg['mapping_backend'] == 'sam_conceptgraphs':
        modules = ['torch', 'torchvision', 'segment_anything', 'cv2']
        if cfg['clip_checkpoint']:
            modules.append('open_clip')
        missing = [name for name in modules if find_spec(name) is None]
        if missing:
            raise ValueError('sam_conceptgraphs 建图环境缺少 ' + ', '.join(missing))
    sys.path.insert(0, str(REPO / 'src'))
    from lightning_vln.adapters.uavon.image_goal import STAGE1_PROTOCOL, tasks, reference_jpeg
    from lightning_vln.core.image_goal.variants import STAGE1, transports
    rows = tasks(cfg)
    inputs = {cfg[key] for key in ('dataset', *WEIGHTS) if cfg.get(key)}
    for path in {row['goal_image'] for row in rows}:
        reference_jpeg(path)
        inputs.add(path)
    hashes = {name: checksum(name) for name in sorted(inputs)}
    disabled = cfg['mapping_backend'] == 'none'
    result = dict(benchmark=BENCHMARK, variant=cfg['variant'], expected=len(rows), scene=cfg['scene'], gpu_started=False,
                  tool_mode=cfg['tool_mode'], mapping_backend=cfg['mapping_backend'],
                  transports=transports(cfg['variant'], cfg['tool_mode']),
                  appearance='none' if disabled else 'openclip_vit_h_14' if cfg['clip_checkpoint'] else 'rgb_histogram',
                  opencv_available=find_spec('cv2') is not None,
                  segmentation='none' if disabled else 'sam_vit_b' if cfg['sam_checkpoint'] else 'rgbd')
    if cfg['variant'] == STAGE1:
        result['metric_protocol'] = STAGE1_PROTOCOL
        result.update({k: cfg[k] for k in ('stage1_search', 'split_observation', 'scale_motion')})
    elif 'stage1_search' in cfg:
        result['stage1_search'] = cfg['stage1_search']
    if action == 'image-prepare':
        if any(root.is_relative_to(REPO / name) for name in ('src', 'scripts')):
            raise ValueError('不能在源码目录内准备实验')
        root.mkdir(parents=True, exist_ok=False)
        frozen = root / 'frozen'
        clone(REPO / 'src', frozen / 'src')
        clone(REPO / 'scripts/portable_experiments', frozen / 'scripts/portable_experiments')
        shutil.copyfile(REPO / 'scripts/experiment.py', frozen / 'scripts/experiment.py')
        if cfg['variant'] == STAGE1:
            for script in ('stage1_review.py', 'stage1_replay.py'):
                shutil.copyfile(REPO / 'scripts' / script, frozen / 'scripts' / script)
        save(frozen / 'config.json', cfg)
        save(root / 'portable-contract.json', dict(root=str(root), benchmark=BENCHMARK,
                                                  inputs=hashes, files=files(frozen)))
        result['prepared'] = str(root)
    return result
