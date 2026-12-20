"""固定照片与航点，检查回放输入隔离，网络仅由模拟服务代替。"""
import json
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from lightning_vln.core.observations import save_observation
from lightning_vln.core.vlm import VLM
from stage1_replay import replay
from test_image_replay import StationaryWorld


def write(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'comparison'
        self.episode = self.root / 'episode'
        self.episode.mkdir()
        world = StationaryWorld()
        world.prepare(np.array([0., 0., -5.]), None)
        (self.episode / 'reference.jpg').write_bytes(world.frames['front'][0])
        self.zip = self.episode / 'observations.zip'
        with ZipFile(self.zip, 'w') as archive:
            for i in (7, 8):
                save_observation(archive, i, world.observe())
        self.marks = [dict(waypoint_id='W77', xyz=[2., 0., -5.], action='explore')]
        write(self.episode / 'trajectory.jsonl', [
            dict(iteration=i, event='decision_observation', position_ned_m=world.position().tolist())
            for i in (7, 8)])
        self.decisions = [
            dict(iteration=i, decision=dict(action='explore', reason=f'history{i}', waypoint_id='private-W'),
                 execution=dict(status='reached', control_commands=i, pose='private-pose'))
            for i in range(10)]
        write(self.episode / 'decisions.jsonl', self.decisions)
        write(self.episode / 'tools.jsonl', [
            dict(iteration=i, event='marks', visible=self.marks) for i in (7, 8)])

    def read(self):
        return json.loads((self.output / 'requests.json').read_text(encoding='utf-8'))['requests']

    def test_v1_without_network_or_answer_leakage(self):
        with patch.object(VLM, '_http_json', side_effect=AssertionError):
            summary = replay(self.episode, self.output)
        self.assertEqual((summary['planned'], summary['skipped']), (12, 0))
        rows = self.read()
        self.assertEqual(rows[0]['iteration'], 7)
        self.assertNotIn('history7', str(rows[:6]))
        self.assertNotIn('history8', str(rows))
        self.assertNotIn('private-', str(rows))
        self.assertIn('history7', str(rows[6:]))
        self.assertEqual(len(rows[0]['images']), 5)
        self.assertTrue(all(r['images'] == rows[0]['images'] and r['marks'] == ['W77'] for r in rows[:6]))
        states = {r['case']: r['input'] for r in rows[:6]}
        self.assertIn('history6', str(states['v1']))
        self.assertNotIn('reason', str(states['no_history_reason']))
        self.assertEqual(states['v3']['options'][0], 'MOVE(W77)')
        self.assertEqual(states['v3']['recent'][-1]['action'], 'move')
        with self.assertRaises(FileExistsError):
            replay(self.episode, self.output)

    def test_v3_has_no_previous_reasons(self):
        for row in self.decisions:
            row['decision'] = dict(action='move', direction=None)
        write(self.episode / 'decisions.jsonl', self.decisions)
        write(self.episode / 'stage1.jsonl', [
            dict(iteration=7, phase='local', visible=self.marks, choice='private-choice')])
        result = replay(self.episode, self.output, steps=[7])
        self.assertEqual(result['skipped'], 3)
        self.assertIn('缺少真实历史理由', result['warning'])
        for row in self.read():
            if 'skipped' not in row:
                name = 'move' if row['case'] == 'v3' else 'explore'
                self.assertEqual({h['action'] for h in row['input']['recent']}, {name})
        self.assertNotIn('private-', str(self.read()))
        self.assertEqual([r['case'] for r in self.read() if 'skipped' in r],
                         ['v1', 'no_view', 'expanded_actions'])

    def test_new_v1_trace_and_actual_queries(self):
        write(self.episode / 'stage1.jsonl', [
            dict(iteration=7, phase='local', visible=self.marks, v1_response={'reason': 'private-now'},
                 recent=[dict(action='explore', reason='last-real-result', status='reached')]),
            dict(iteration=7, phase='handoff', choice='private-next'),
            dict(iteration=7, phase='local', choice='private-scan')])
        calls = []

        def http(request):
            body = json.loads(request.data)
            self.assertNotIn('private-', str(body))
            calls.append([c for c in body['messages'][1]['content'] if c['type'] == 'image_url'])
            keys = body['response_format']['json_schema']['schema']['required']
            data = dict(choice='MOVE(W77)', action='explore', waypoint_id='W77', view='front', reason='test',
                        scene_shared=False, prefer_current=False, camera='', direction='')
            reply = json.dumps({k: data[k] for k in keys})
            return dict(choices=[dict(finish_reason='stop', message=dict(content=reply))])

        with patch.object(VLM, '_http_json', side_effect=http):
            replay(self.episode, self.output, steps=[7], run=True, base_url='http://localhost/v1',
                   model='test', tool_mode='json_schema')
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(images == calls[0] for images in calls))
        self.assertIn('last-real-result', str(self.read()[0]))
        rows = (self.output / 'results.jsonl').read_text().splitlines()
        self.assertEqual(json.loads(rows[-1])['response']['choice'], 'MOVE(W77)')

    def test_function_calling_and_reference_metadata(self):
        original = self.root / 'raw.jpg'
        exif = Image.Exif()
        exif[270] = 'private-location'
        Image.new('RGB', (16, 16), 'red').save(original, exif=exif)
        (self.episode / 'reference.jpg').unlink()
        with self.assertRaisesRegex(ValueError, '--reference'):
            replay(self.episode, self.output)

        def http(request):
            body = json.loads(request.data)
            fn = body['tools'][0]['function']
            ref = body['messages'][1]['content'][2]['image_url']['url']
            with Image.open(BytesIO(base64.b64decode(ref.split(',')[1]))) as image:
                self.assertFalse(image.getexif())
            args = dict(view='front', choice='MOVE(W77)', scene_shared=False,
                        prefer_current=False, reason='test', waypoint_id='W77')
            payload = json.dumps({k: args[k] for k in fn['parameters']['required']})
            call = dict(id='test', type='function', function=dict(name=fn['name'], arguments=payload))
            return dict(choices=[dict(finish_reason='tool_calls', message=dict(tool_calls=[call]))])

        with patch.object(VLM, '_http_json', side_effect=http) as service:
            replay(self.episode, self.output, steps=[7], run=True, reference=original,
                   base_url='http://localhost/v1', model='test')
        self.assertEqual(service.call_count, 6)

    def test_previous_shared_frame_outside_search_protocol(self):
        write(self.episode / 'tools.jsonl', [
            dict(iteration=6, event='scene', call=dict(scene_shared=True)),
            dict(iteration=7, event='marks', visible=self.marks)])
        with self.assertRaisesRegex(ValueError, '起步阶段'):
            replay(self.episode, self.output, steps=[7])

    def global_rows(self):
        world = StationaryWorld()
        world.prepare(np.array([0., 0., -5.]), None)
        steps = (0, 29, 30, 31, 32)
        photos = {}
        with ZipFile(self.zip, 'w') as archive:
            for i in steps:
                obs = world.observe()
                buf = BytesIO()
                Image.new('RGB', (128, 128), (20 + i * 5, 0, 20)).save(buf, 'JPEG')
                obs.views['front'].rgb = buf.getvalue()
                photos[i] = sha256(buf.getvalue()).hexdigest()
                save_observation(archive, i, obs)
        write(self.episode / 'trajectory.jsonl', [
            dict(iteration=i, event='decision_observation', position_ned_m=world.position().tolist())
            for i in steps])
        modes = ['MOVE(W77)', 'SCAN(left)', 'SCAN(right)', 'SCAN(back)']
        photos_options = [f'{action}({name})' for action in ('KEEP', 'REUSE') for name in obs.views]
        rows = [dict(iteration=0, phase='handoff', choice='KEEP(front)')]
        rows.extend(dict(iteration=i, phase='global', previous_iteration=i-1,
                         sources={'local': dict(iteration=0, camera='front')},
                         recent=[dict(action='move', direction=None, status='reached',
                                      translation_commanded=True, reason='private-reason')],
                         visible=[dict(self.marks[0], kind='explore')], choice='private-choice',
                         options=modes + photos_options + ['REVISIT(local)']) for i in steps[2:])
        write(self.episode / 'stage1.jsonl', rows)
        return rows, photos

    def test_global_replay_current_raw_and_marked_same_history(self):
        _, photos = self.global_rows()
        (self.episode / 'decisions.jsonl').unlink()
        with patch.object(VLM, '_http_json', side_effect=AssertionError):
            result = replay(self.episode, self.output, global_observation=True)
        self.assertEqual((result['planned'], result['tool_mode']), (6, 'json_schema'))
        rows = self.read()
        self.assertNotIn('private-', str(rows))
        for step, joint, raw in zip((30, 31, 32), rows[::2], rows[1::2]):
            self.assertEqual((joint['case'], raw['case']), ('joint', 'observation'))
            self.assertEqual((joint['marks'], raw['marks']), (['W77'], []))
            self.assertEqual(joint['input']['options'][4:], raw['input']['options'][1:])
            self.assertEqual(raw['input']['options'][0], 'CONTINUE')
            self.assertNotIn('recent', raw['input'])
            self.assertNotIn('W77', str(raw['input']))
            self.assertEqual(raw['images']['当前相机 front'], photos[step])
            self.assertNotEqual(raw['images']['当前相机 front'], joint['images']['当前相机 front'])
            for row in (joint, raw):
                self.assertEqual(len(row['images']), 10)
                self.assertEqual(row['images']['local 实拍 第0轮 front'], photos[0])
                self.assertEqual(row['images']['上轮实拍 front'], photos[step-1])

    def test_global_replay_independent_choices_without_motion(self):
        self.global_rows()
        replies = iter(['MOVE(W77)', 'REUSE(left)'])

        def http(request):
            body = json.loads(request.data)
            self.assertNotIn('private-', str(body))
            answer = next(replies)
            if answer == 'REUSE(left)':
                self.assertNotIn('W77', str(body['messages'][1]['content'][0]))
            return dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps({'choice': answer})))])

        with patch.object(VLM, '_http_json', side_effect=http):
            replay(self.episode, self.output, global_observation=True, steps=[31], run=True,
                   base_url='http://localhost/v1', model='test')
        rows = (self.output / 'results.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(row)['response']['choice'] for row in rows], ['MOVE(W77)', 'REUSE(left)'])

    def test_global_replay_rejects_wrong_source_or_split_request_before_network(self):
        rows, _ = self.global_rows()
        for changes in [dict(previous_iteration=28),
                        dict(sources={'local': dict(iteration=0, camera='left')}),
                        dict(sources={'local': dict(iteration=32, camera='front')}),
                        dict(options=['CONTINUE', 'KEEP(front)'])]:
            write(self.episode / 'stage1.jsonl', [*rows[:2], dict(rows[2], **changes), rows[3]])
            with (self.subTest(changes=changes), patch.object(VLM, '_http_json', side_effect=AssertionError),
                  self.assertRaises(ValueError)):
                replay(self.episode, self.output, global_observation=True, run=True,
                       base_url='http://localhost/v1', model='test')
            self.assertFalse(self.output.exists())

    def test_reject_incomplete_or_invalid_frames_before_network(self):
        with self.assertRaisesRegex(ValueError, '--model'):
            replay(self.episode, self.output, run=True)
        with self.assertRaisesRegex(ValueError, '原回合'):
            replay(self.episode, self.episode / 'invalid')
        write(self.episode / 'tools.jsonl', [
            dict(iteration=7, event='marks', visible=self.marks),
            dict(iteration=8, event='marks', visible=[dict(self.marks[0], xyz=[50., 0., -5.])])])
        with patch.object(VLM, '_http_json', side_effect=AssertionError), self.assertRaisesRegex(ValueError, 'Mark'):
            replay(self.episode, self.output, run=True, base_url='http://localhost/v1', model='test')
        self.zip.unlink()
        with self.assertRaisesRegex(ValueError, 'observations.zip'):
            replay(self.episode, self.output)
        self.assertFalse(self.output.exists())
