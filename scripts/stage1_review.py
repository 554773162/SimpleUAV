"""离线取景盲评。仅向评审者提供 blind/，保留 private.json 供结算。"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from secrets import token_hex
from zipfile import ZipFile

from PIL import Image


CAMERAS = ('front', 'left', 'right', 'down')
PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>整图取景盲评</title>
<style>body{max-width:1100px;margin:auto;font:16px/1.6 sans-serif}
img{width:49%;vertical-align:middle}section{border-top:1px solid #aaa;padding:1em}</style>
<h1>整图取景盲评</h1>
<p>左为参考照片，右为待判断的单路实拍。只有整体构图、观察方位、相对尺度、透视关系和遮挡顺序均与参考图吻合，才算对齐。
局部相似或仅处于同一场景不足以确认对齐。无需恢复原始拍摄坐标，也无需识别指定物体。
按编号在 labels.csv 的 label 列填写 yes（对齐）、no（未对齐）或
unsure（无法判断）。未审请留空。</p>
"""


def _png(data, path):
    # 移除时间、相机与 EXIF 信息，不对解码后的 RGB 像素再做有损压缩。
    with Image.open(BytesIO(data)) as image:
        rgb = image.convert('RGB')
        rgb.info.clear()
        rgb.save(path)


def _alignment_options(directory, summary):
    """同一轮可能有多次调用，按相机合并真实提供的 ALIGN 选项，不从阶段或回答推定。"""
    trace = directory / 'stage1.jsonl'
    if not trace.is_file():
        return None
    offered, seen, requests = set(), set(), 0
    with trace.open(encoding='utf-8') as stream:
        for line in stream:
            event = json.loads(line)
            step, options = event['iteration'], event['options']
            if (type(step) is not int or not 0 <= step < summary['decisions']
                    or not isinstance(options, list) or not event.get('phase')):
                raise ValueError('stage1.jsonl 中的决策轮次、阶段或选项无效')
            seen.add(step)
            if event['phase'] != 'arrival_turn':
                requests += 1
            offered.update((step, camera) for camera in CAMERAS if f'ALIGN({camera})' in options)
    if (not requests or len(seen) != summary['decisions']
            or requests != summary.get('stage1_requests', requests)):
        return None
    return offered


def _collect(results):
    episodes, images, references = [], {}, {}
    summary = json.loads((results / 'summary.json').read_bytes())
    for directory in sorted(results.glob('episode_*')):
        row = json.loads((directory / 'summary.json').read_bytes())
        count = row.get('decisions')
        if row.get('variant') != 'stage1' or type(count) is not int or count < 0:
            raise ValueError('只接受已结算的 Stage 1 回合')
        status, alignment = row['status'], row['alignment']
        if status == 'aligned' and (not alignment or alignment['iteration'] != count - 1
                                    or not count or alignment['camera'] not in CAMERAS):
            raise ValueError('ALIGN 必须选择最后一轮当前相机')
        reference = (directory / 'reference.jpg').read_bytes()
        ref = sha256(reference).hexdigest()
        references.setdefault(ref, ('R' + token_hex(8), reference))
        offered = _alignment_options(directory, row)
        episode = dict(episode_id=str(row['episode_id']), status=status, selected=None, views={},
                       offered=[] if offered is not None else None)
        with ZipFile(directory / 'observations.zip') as archive:
            names = sorted(n for n in archive.namelist() if n.endswith('.jpg'))
        expected = {f'{i:04d}/{camera}.jpg': (i, camera) for i in range(count) for camera in CAMERAS}
        if names != sorted(expected):
            raise ValueError('归档中的四路实拍与决策轮次不一致')
        for name, (i, camera) in expected.items():
            key = 'V' + token_hex(8)
            episode['views'][key] = dict(iteration=i, camera=camera)
            if offered is not None and (i, camera) in offered:
                episode['offered'].append(key)
            if status == 'aligned' and i == alignment['iteration'] and camera == alignment['camera']:
                if offered is not None and (i, camera) not in offered:
                    raise ValueError('结算选中的相机未提供 ALIGN 选项')
                episode['selected'] = key
            images[key] = (references[ref][0], directory / 'observations.zip', name)
        episodes.append(episode)
    if (not episodes or len(episodes) != summary['total_finished']
            or len({e['episode_id'] for e in episodes}) != len(episodes)):
        raise ValueError('回合数量或编号与汇总不符')
    return episodes, images, references


def export(results, output):
    if (output.resolve().is_relative_to(results.resolve())
            or any((p / 'portable-contract.json').exists() for p in output.resolve().parents)):
        raise ValueError('盲评目录必须位于已准备的实验和结果目录之外')
    episodes, images, references = _collect(results)
    output.mkdir(parents=True, exist_ok=False)
    blind = output / 'blind'
    blind.mkdir()
    for key, data in references.values():
        _png(data, blind / f'{key}.png')
    with (blind / 'labels.csv').open('w', encoding='utf-8-sig', newline='') as sheet, \
            (blind / 'index.html').open('w', encoding='utf-8') as page:
        writer = csv.writer(sheet)
        writer.writerow(['id', 'label'])
        page.write(PAGE)
        # 按随机编号写文件，目录排序和写入时序都不对应飞行顺序。
        for key in sorted(images):
            ref, archive, member = images[key]
            with ZipFile(archive) as z:
                _png(z.read(member), blind / f'{key}.png')
            writer.writerow([key, ''])
            page.write(f'<section id="{key}">{key}<br><img loading="lazy" src="{ref}.png">'
                       f'<img loading="lazy" src="{key}.png"></section>\n')
    (output / 'private.json').write_text(json.dumps(episodes, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(views=len(images), share_only=str(blind))


def score(output):
    episodes = json.loads((output / 'private.json').read_bytes())
    labels = {}
    with (output / 'blind/labels.csv').open(encoding='utf-8-sig', newline='') as sheet:
        reader = csv.reader(sheet)
        if next(reader, None) != ['id', 'label']:
            raise ValueError('请保留 id,label 表头')
        for key, value in reader:
            label = value.strip().lower()
            if key in labels or label not in ('yes', 'no', 'unsure', ''):
                raise ValueError('编号重复或 label 无效')
            labels[key] = label
    if set(labels) != {key for episode in episodes for key in episode['views']}:
        raise ValueError('盲评表与本次导出不匹配')

    def any_match(candidates):
        if 'yes' in candidates:
            return True
        return None if 'unsure' in candidates else False

    rows = []
    for episode in episodes:
        values = [labels[key] for key in episode['views']]
        selected = episode['selected']
        offered = episode.get('offered')
        acquired = acquired_when_offered = selected_match = None
        if values and '' not in values:
            acquired = any_match(values)
            if offered is not None:
                acquired_when_offered = any_match([labels[key] for key in offered])
            if selected and labels[selected] != 'unsure':
                selected_match = labels[selected] == 'yes'
        rows.append(dict(episode_id=episode['episode_id'], status=episode['status'], views=len(values),
                         missing=values.count(''), unsure=values.count('unsure'),
                         offered_views=None if offered is None else len(offered),
                         acquired=acquired, acquired_when_offered=acquired_when_offered,
                         selected_match=selected_match,
                         selected=episode['views'].get(selected)))

    def rate(values):
        known = [v for v in values if v is not None]
        return dict(matches=sum(known), denominator=len(known), rate=sum(known) / len(known) if known else None)

    def selected_given(field):
        # 曾有匹配图却未确认（含碰撞）记未选中。确认图本身无法判断时不推定成败。
        return rate(r['selected_match'] if r['selected'] else False for r in rows if r[field] is True)

    return dict(episodes=rows, missing=sum(r['missing'] for r in rows), unsure=sum(r['unsure'] for r in rows),
                acquisition_rate=rate(r['acquired'] for r in rows),
                acquired_when_offered=rate(r['acquired_when_offered'] for r in rows),
                selection_given_acquired=selected_given('acquired'),
                selection_given_eligible=selected_given('acquired_when_offered'),
                alignment_precision=rate(r['selected_match'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    make = commands.add_parser('export', help='将 Stage 1 结果导出到新目录')
    make.add_argument('--results', required=True, type=Path)
    make.add_argument('--output', required=True, type=Path)
    make.set_defaults(func=export)
    read = commands.add_parser('score', help='根据盲评表结算')
    read.add_argument('--output', required=True, type=Path)
    read.set_defaults(func=score)
    args = vars(parser.parse_args())
    fn = args.pop('func')
    print(json.dumps(fn(**args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
