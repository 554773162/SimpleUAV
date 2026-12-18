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


def layout(action="align", shared=True, prefer=True):
    """独立于航点、实例 ID 和标注点的两要素取景报告。"""
    elements = [dict(name="red patch", layer="foreground", side="center", ref_bbox=[]),
                dict(name="grey plane", layer="background", side="left", ref_bbox=[])]
    detections = [
        dict(name=item["name"], cameras=["front"] if shared else [], bbox=box if shared else [], scale_axis="none",
             evidence=item["name"] + " in front camera" if shared else "not seen")
        for item, box in zip(elements, [[425, 425, 575, 575], [50, 100, 300, 700]])]
    relation = ("aligned" if action == "align" else "side_or_above") if shared else "unseen"
    return dict(ref_elements=elements, observed_element_camera_map=detections,
                relative_azimuth_and_scale=relation, view="front", prefer_current=prefer,
                layout_comparison="patch in front of plane" if shared else "neither region visible")


class ImageReplayTests(unittest.TestCase):
    def play(self, distance, *, decisions=2):
        world = StationaryWorld()
        phases, bindings = [], []
        xyz = [0., 0., -2.]
        bind = dict(action='bind', appearance='supported', ownership='supported',
                    conflict='', label='red object', description='clear boundary', reason='in front')
        stop = dict(action='stop', waypoint_id='', reason='close enough')
        replies = [
            ('layout', layout()),
            ('scene', dict(action='align', waypoint_id='', reason='same view')),
            ('identify', bind),
            ('navigate', stop),
            ('identify', bind),
            ('navigate', stop),
        ]

        def respond(request):
            body = json.loads(request.data)
            response_schema = body['response_format']['json_schema']
            phase, reply = replies[len(phases)]
            self.assertEqual(response_schema['name'], 'image_goal_' + phase)
            phases.append(phase)
            properties = response_schema['schema']['properties']
            if phase != 'layout':
                self.assertIn(reply['action'], properties['action']['enum'])
            messages = body['messages']
            content = messages[1]['content']
            state = json.loads(content[0]['text'])
            for marker in ('staged-private', str(distance), 'geodesic_distance', 'true_name', 'goal_image'):
                self.assertNotIn(marker, json.dumps(messages, ensure_ascii=False))
            if phase in ('layout', 'scene'):
                self.assertNotIn('id', properties)
                self.assertNotIn('scene_shared', properties)
                if phase == 'layout':
                    self.assertNotIn('marks', state)
                    self.assertNotIn('waypoint_id', properties)
                    self.assertGreaterEqual(properties['ref_elements']['minItems'], 2)
                else:
                    self.assertNotIn('explore', properties['action']['enum'])
                    self.assertNotIn('explore', state['marks'])
                self.assertFalse({'regions', 'binding', 'entities', 'audit'}.intersection(state))
                self.assertNotIn('目标', messages[0]['content'])
                self.assertNotIn('寻找其中的同一物体实例', str(messages))
                images = [part['image_url']['url'] for part in content if part['type'] == 'image_url']
                self.assertEqual(len(images), 5)  # 参考图及四路实拍图，不包含俯视示意图
                pixels = [base64.b64decode(url.split(',')[1]) for url in images]
                if phase == 'layout':
                    self.assertEqual(pixels[1:], [rgb for rgb, _, _ in world.frames.values()])
                for image in pixels:
                    self.assertNotIn(b'staged-private', image)
            else:
                if phase == 'identify':
                    self.assertTrue(any(r.get('status') == 'live_only' and r['bbox'] is None
                                        for r in state['regions']))
                    foreground, = [r['id'] for r in state['regions'] if r.get('status') != 'live_only' and r['depth_m'] < 4.]
                    bindings.append(foreground)
                else:
                    self.assertEqual(state['binding'], bindings[-1])
                    self.assertEqual(state['audit']['stage'], 'propose' if len(bindings) == 1 else 'confirm')
                    self.assertNotIn('propose_stop', properties['action']['enum'])
                    self.assertNotIn('need', properties)
                    if len(bindings) == 2:
                        self.assertEqual(state['last_status'], 'stop_proposed')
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
                                                dataset='episodes.json', decisions=decisions))
            with patch.object(adapter, 'AirSimWorld', return_value=world), \
                    patch.object(adapter.VLM, '_http_json', side_effect=respond):
                metrics = adapter.run(launcher.configure(root / 'config.json'), root / 'results')
            self.assertEqual(phases, ['layout', 'scene'] + ['identify', 'navigate'] * decisions)
            self.assertEqual(len(set(bindings)), 1)
            self.assertGreaterEqual(world.time, decisions)
            episode = root / 'results/episode_0000'
            steps = [json.loads(line) for line in (episode / 'decisions.jsonl').read_text().splitlines()]
            self.assertEqual([s['decision']['action'] for s in steps], ['stop'] * decisions)
            self.assertEqual([s['execution']['status'] for s in steps], ['stop_proposed', 'stop'][:decisions])
            self.assertEqual([s['execution']['position_ned_m'] for s in steps], [xyz] * decisions)
            summary = core.read(episode / 'summary.json')
            self.assertEqual(summary['status'], 'stop' if decisions == 2 else 'decision_limit')
            self.assertEqual(summary['decisions'], decisions)
            self.assertEqual(summary['success_distance_m'], 5.)
            self.assertAlmostEqual(metrics['ne_m'], distance)
            return metrics['sr']

    def test_only_offline_scoring_sees_annotation(self):
        self.assertEqual(self.play(4.87654321), 1)
        self.assertEqual(self.play(5.12345678), 0)

    def test_last_step_proposal_is_not_terminal_success(self):
        self.assertEqual(self.play(4.87654321, decisions=1), 0)
