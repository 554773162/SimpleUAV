"""真实协议、VLM 传输封装、几何和状态机联调，仅替换 HTTP 与 AirSim。"""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lightning_vln.adapters.uavon import image_goal as adapter
from lightning_vln.core.types import Observation, View
from portable_experiments import core, image_goal as launcher


class StationaryWorld:
    def __init__(self):
        self.time = 0
        self.last_prepare = {}
        self.frames = {}
        s = 2 ** -.5
        rotations = dict(front=[0, 0, 0, 1], left=[0, 0, -s, s], right=[0, 0, s, s], down=[0, -s, 0, s])
        for name, q in rotations.items():
            image = Image.new('RGB', (128, 128), 'grey')
            depth = np.full((64, 64), 18., dtype=np.float32)
            if name == 'front':
                image.paste('red', (48, 48, 80, 80))
                depth[24:40, 24:40] = 3.
            encoded = BytesIO()
            image.save(encoded, 'JPEG', quality=95)
            self.frames[name] = (encoded.getvalue(), depth, np.array(q))

    def prepare(self, position, quaternion):
        self.xyz = position.copy()

    def position(self):
        return self.xyz.copy()

    def observe(self, with_rgb=True):
        self.time += 1
        return Observation(self.position(), {
            name: View(rgb if with_rgb else b'', depth, self.position(), q, 90., self.time)
            for name, (rgb, depth, q) in self.frames.items()})

    def face(self, goal):
        return True

    def advance(self, velocity, seconds):
        raise AssertionError('拟停位就是当前位置，不应推进')

    def collided(self):
        return False

    def collision_record(self):
        return dict(spawn_collision=False, collision_phase=None)

    def hold(self):
        pass

    def close(self):
        pass


class ImageReplayTests(unittest.TestCase):
    def play(self, distance):
        world = StationaryWorld()
        phases, bindings = [], []
        xyz = [0., 0., -2.]
        motion = dict(xyz=xyz, yaw_deg=0., reason='same view')
        bind = dict(action='bind', appearance='supported', ownership='supported',
                    conflict='', label='red object', description='clear boundary', reason='in front')
        waypoint = dict(need='verify', waypoint_id='', **motion)
        replies = [
            ('scene', dict(action='align', scene_shared=True, view='front', azimuth_error_deg=0., **motion)),
            ('identify', bind),
            ('navigate', dict(action='propose_stop', **waypoint)),
            ('identify', bind),
            ('navigate', dict(action='stop', **waypoint)),
        ]

        def respond(request):
            body = json.loads(request.data)
            response_schema = body['response_format']['json_schema']
            phase, reply = replies[len(phases)]
            self.assertEqual(response_schema['name'], 'image_goal_' + phase)
            phases.append(phase)
            properties = response_schema['schema']['properties']
            self.assertIn(reply['action'], properties['action']['enum'])
            messages = body['messages']
            content = messages[1]['content']
            state = json.loads(content[0]['text'])
            for marker in ('staged-private', str(distance), 'geodesic_distance', 'true_name', 'goal_image'):
                self.assertNotIn(marker, json.dumps(messages, ensure_ascii=False))
            if phase == 'scene':
                self.assertNotIn('id', properties)
                self.assertFalse({'regions', 'binding', 'entities', 'audit'}.intersection(state))
                self.assertNotIn('目标', messages[0]['content'])
                self.assertNotIn('寻找其中的同一物体实例', str(messages))
                images = [part['image_url']['url'] for part in content if part['type'] == 'image_url']
                self.assertEqual(len(images), 5)
                for url in images:
                    self.assertNotIn(b'staged-private', base64.b64decode(url.split(',')[1]))
            else:
                if phase == 'identify':
                    self.assertTrue(any(r.get('status') == 'live_only' and r['bbox'] is None
                                        for r in state['regions']))
                    foreground, = [r['id'] for r in state['regions'] if r.get('status') != 'live_only' and r['depth_m'] < 4.]
                    bindings.append(foreground)
                else:
                    self.assertEqual(state['binding'], bindings[-1])
                    self.assertFalse(state['audit']['risk'])
                    self.assertEqual(state['audit']['proposed_arrival'], reply['action'] == 'stop')
                    if reply['action'] == 'propose_stop':
                        self.assertNotIn('stop', properties['action']['enum'])
                reply = dict(reply, id=bindings[-1])
                self.assertIn(reply['id'], properties['id']['enum'])
            self.assertEqual(set(reply), set(properties))
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(reply)}}]}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metadata = Image.Exif()
            metadata[270] = 'staged-private'
            with Image.open(BytesIO(world.frames['front'][0])) as front:
                front.save(root / 'staged-private.jpg', exif=metadata)
            row = dict(episode_id='staged-private-123', map_name='staged-private-scene',
                       pose=[distance, 0., -2.], true_name='staged-private-label',
                       goal_image='staged-private.jpg', description='staged-private-description',
                       start_pose=dict(start_position=xyz, start_quaternionr=[0, 0, 0, 1]))
            core.save(root / 'episodes.json', [row])
            core.save(root / 'config.json', dict(schema=1, benchmark=launcher.BENCHMARK,
                                                scene=row['map_name'], model='fake',
                                                dataset='episodes.json', decisions=2))
            with patch.object(adapter, 'AirSimWorld', return_value=world), \
                    patch.object(adapter.VLM, '_http_json', side_effect=respond):
                metrics = adapter.run(launcher.configure(root / 'config.json'), root / 'results')
            self.assertEqual(phases, [phase for phase, _ in replies])
            self.assertEqual(bindings[0], bindings[1])
            self.assertGreaterEqual(world.time, 2)
            summary = core.read(root / 'results/episode_0000/summary.json')
            self.assertEqual((summary['status'], summary['decisions']), ('stop', 2))
            self.assertEqual(summary['success_distance_m'], 5.)
            self.assertAlmostEqual(metrics['ne_m'], distance)
            return metrics['sr']

    def test_only_offline_scoring_sees_annotation(self):
        self.assertEqual(self.play(4.87654321), 1)
        self.assertEqual(self.play(5.12345678), 0)
