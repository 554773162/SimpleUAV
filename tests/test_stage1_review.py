"""无目标标注的取景盲评回归。"""
import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from PIL import Image

from stage1_review import CAMERAS, export, score


class ReviewTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.results = Path(root.name) / 'results'
        self.output = Path(root.name) / 'package'
        self.sheet = self.output / 'blind/labels.csv'
        self.results.mkdir()
        exif = Image.Exif()
        exif[306] = '2020:01:02 00:00:00'
        image = BytesIO()
        Image.new('RGB', (10, 10), 'red').save(image, 'JPEG', exif=exif)
        self.image = image.getvalue()

    def episode(self, status='aligned', count=2, cameras=CAMERAS):
        n = len(list(self.results.glob('episode_*')))
        path = self.results / f'episode_{n:04d}'
        path.mkdir()
        (path / 'reference.jpg').write_bytes(self.image)
        with ZipFile(path / 'observations.zip', 'w') as archive:
            for i in range(count):
                for camera in cameras:
                    archive.writestr(f'{i:04d}/{camera}.jpg', self.image)
                archive.writestr(f'{i:04d}/cameras.json', 'not for review')
        selected = dict(iteration=count - 1, camera='right') if status == 'aligned' else None
        row = dict(episode_id=f'private-episode-{n}', variant='stage1', decisions=count,
                   status=status, alignment=selected)
        (path / 'summary.json').write_text(json.dumps(row))
        (self.results / 'summary.json').write_text(json.dumps(dict(total_finished=n + 1)))
        return path

    def package(self):
        export(self.results, self.output)
        return json.loads((self.output / 'private.json').read_text())

    def fill(self, rows):
        with self.sheet.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'label'])
            writer.writerows(rows)

    def test_blind_assets_and_distinct_outcomes(self):
        for status in ['aligned', 'aligned', 'aligned', 'decision_limit', 'collision']:
            self.episode(status)
        episodes = self.package()
        self.assertEqual(len(episodes), 5)
        blind = self.sheet.parent
        html = (blind / 'index.html').read_text()
        for secret in ('private-episode', 'episode_', 'alignment', 'right', 'collision', 'decision_limit'):
            self.assertNotIn(secret, html + self.sheet.read_text())
        self.assertEqual(len(list(blind.glob('V*.png'))), 40)
        for image in blind.glob('*.png'):
            with Image.open(image) as frame:
                self.assertFalse(frame.getexif())
        # a. 命中 b. 曾获得却错选 c. 未获得 d/e. 有机会但无有效确认
        labels = {}
        for i, episode in enumerate(episodes):
            for key, view in episode['views'].items():
                hit = view == (dict(iteration=1, camera='right') if i == 0 else dict(iteration=0, camera='left'))
                labels[key] = 'yes' if hit and i != 2 else 'no'
        self.fill(labels.items())
        report = score(self.output)
        self.assertEqual(report['acquisition_rate'], dict(denominator=5, matches=4, rate=.8))
        self.assertEqual(report['selection_given_acquired'], dict(denominator=4, matches=1, rate=.25))
        self.assertEqual(report['alignment_precision'], dict(denominator=3, matches=1, rate=1/3))
        self.assertEqual([v['selected_match'] for v in report['episodes']], [True, False, False, None, None])
        with self.assertRaises(FileExistsError):
            export(self.results, self.output)

    def test_offered_by_iteration_and_camera_including_invalid_replies(self):
        for status in ('aligned', 'aligned', 'decision_limit', 'decision_limit', 'decision_limit'):
            episode = self.episode(status)
            requests = [
                dict(iteration=0, phase='local', options=['KEEP(front)']),
                dict(iteration=1, phase='orbit', options=['KEEP(left)']),
                dict(iteration=1, phase='review', options=['ALIGN(right)', 'ALIGN(front)'], choice=None),
                dict(iteration=1, phase='local', options=['SCAN(back)']),
            ]
            (episode / 'stage1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
        episodes = self.package()
        blind = self.sheet.parent
        self.assertNotIn('ALIGN', (blind / 'index.html').read_text() + self.sheet.read_text())
        # a. 仅早期命中 b. 正确确认 c. 有机会未选 d. 同一轮另一相机命中 e. 无法判断
        labels = {}
        for episode, match in zip(episodes, [(0, 'right'), (1, 'right'), (1, 'front'), (1, 'left'), None]):
            for key, view in episode['views'].items():
                labels[key] = 'yes' if match == (view['iteration'], view['camera']) else 'no'
        labels[episodes[-1]['offered'][0]] = 'unsure'
        self.fill(labels.items())
        report = score(self.output)
        self.assertEqual([e['offered_views'] for e in report['episodes']], [2] * 5)
        self.assertEqual([e['acquired_when_offered'] for e in report['episodes']], [False, True, True, False, None])
        self.assertEqual(report['acquisition_rate'], dict(denominator=4, matches=4, rate=1.))
        self.assertEqual(report['acquired_when_offered'], dict(denominator=4, matches=2, rate=.5))
        self.assertEqual(report['selection_given_acquired'], dict(denominator=4, matches=1, rate=.25))
        self.assertEqual(report['selection_given_eligible'], dict(denominator=2, matches=1, rate=.5))
        labels[episodes[1]['offered'][0]] = ''
        self.fill(labels.items())
        self.assertEqual(score(self.output)['selection_given_eligible']['denominator'], 1)

    def test_missing_partial_and_no_offers_are_distinct(self):
        self.episode()
        for n in (1, 2):
            episode = self.episode('decision_limit')
            requests = [dict(iteration=i, phase='local', options=['SCAN(back)']) for i in range(n)]
            (episode / 'stage1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
        episodes = self.package()
        self.fill([(key, 'yes') for episode in episodes for key in episode['views']])
        report = score(self.output)
        self.assertEqual([e['acquired_when_offered'] for e in report['episodes']], [None, None, False])
        self.assertEqual([e['offered_views'] for e in report['episodes']], [None, None, 0])
        self.assertIsNone(report['selection_given_eligible']['rate'])

    def test_unknown_missing_and_no_views(self):
        self.episode()
        self.episode('collision', count=0)
        episode, _ = self.package()
        incomplete = score(self.output)
        self.assertEqual(incomplete['missing'], 8)
        self.assertIsNone(incomplete['acquisition_rate']['rate'])
        labels = dict.fromkeys(episode['views'], 'no')
        labels[episode['selected']] = 'unsure'
        self.fill(labels.items())
        report = score(self.output)
        self.assertEqual(report['unsure'], 1)
        self.assertEqual(report['acquisition_rate']['denominator'], 0)
        labels[next(iter(labels))] = 'yes'
        self.fill(labels.items())
        report = score(self.output)
        self.assertEqual(report['acquisition_rate']['rate'], 1)
        self.assertIsNone(report['selection_given_acquired']['rate'])
        labels[episode['selected']] = ''
        self.fill(labels.items())
        self.assertIsNone(score(self.output)['acquisition_rate']['rate'])

    def test_reject_unrelated_labels_and_archive_gaps(self):
        bad = self.episode(cameras=['front', 'left', 'down'])
        with self.assertRaises(ValueError):
            self.package()
        with ZipFile(bad / 'observations.zip', 'a') as archive:
            for i in (0, 1):
                archive.writestr(f'{i:04d}/right.jpg', self.image)
        episode, = self.package()
        rows = [(k, 'yes') for k in episode['views']]
        for changed in [rows[:-1], rows + [rows[0]], rows + [('foreign', 'no')],
                        [(rows[0][0], 'maybe')] + rows[1:]]:
            self.fill(changed)
            with self.assertRaises(ValueError):
                score(self.output)


if __name__ == '__main__':
    unittest.main()
