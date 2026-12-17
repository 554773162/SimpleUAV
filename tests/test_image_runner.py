"""Image-Goal 的输入隔离、冻结、独立评分，不启动模型和 AirSim。"""
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from lightning_vln.adapters.uavon import image_goal as adapter
from portable_experiments import core, image_goal as launcher


class ImageRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.path = self.base / 'cfg.json'
        self.output = self.base / 'experiment'
        self.image = self.base / 'private-label.jpg'
        metadata = Image.Exif()
        metadata[270] = 'private-label'
        Image.new('RGB', (12, 9), 'white').save(self.image, exif=metadata)
        self.cfg = dict(schema=1, benchmark='uavon-image-goal', model='local', scene='NYC_test',
                        dataset='tasks.json')
        self.task = dict(episode_id=1, map_name='NYC_test', goal_image=self.image.name,
                         start_pose=dict(start_position=[0, 0, -1], start_quaternionr=[0, 0, 0, 1]),
                         true_name='secret', instruction='secret', pose=[[0, 0, 4]])
        core.save(self.path, self.cfg)
        core.save(self.base / 'tasks.json', [self.task])

    def test_input_validation(self):
        for field in (dict(goal_image=self.image.name), dict(success_distance=20),
                      dict(decisions=True), dict(ref_fov=180), dict(benchmark='uavon'),
                      dict(tool_mode='auto')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                core.save(self.path, self.cfg | field)
                launcher.configure(self.path)
        core.save(self.path, self.cfg)
        config = launcher.configure(self.path)
        for rows in ([self.task, self.task], [dict(self.task, pose=[[1, 2, 3], [4, 5, 6]])],
                     [dict(self.task, map_name='other')], [dict(self.task, info={'geodesic_distance': -1})]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                core.save(self.base / 'tasks.json', rows)
                adapter.tasks(config)

    def test_freeze_detects_changed_image_and_sources(self):
        with patch.object(launcher, 'verify_bundle') as verify, patch.object(adapter, 'AirSimWorld') as world:
            receipt = launcher.command('image-prepare', self.path, self.output)
            self.assertFalse(receipt['gpu_started'])
            verify.assert_called_once_with(core.REPO / 'src')
            world.assert_not_called()
        frozen = launcher.verified_snapshot(self.output)
        self.assertTrue((frozen / 'scripts/experiment.py').exists())
        image_bytes = self.image.read_bytes()
        self.image.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '外部任务'):
            launcher.verified_snapshot(self.output)
        self.image.write_bytes(image_bytes)
        (frozen / 'src/unregistered.py').write_text('x=1')
        with self.assertRaisesRegex(ValueError, '冻结源码'):
            launcher.verified_snapshot(self.output)
        with self.assertRaises(ValueError):
            core.verify_output(self.output)

    def simulate(self, contact=False):
        world = Mock(last_prepare={})
        world.collided.return_value = contact
        world.collision_record.return_value = dict(spawn_collision=contact,
                                                  collision_phase='spawn' if contact else None)
        def navigate(w, model, reference, output, limits, **kwargs):
            self.assertIs(w, world)
            self.assertEqual(limits.stop_distance, 5.0)
            self.assertIsNone(model.goal_image)
            self.assertFalse(model.current_target_evidence)
            self.assertEqual(set(kwargs), {'segmenter', 'ref_fov', 'alignment_budget',
                                           'verification_budget', 'min_baseline_deg'})
            self.assertNotIn(b'private-label', reference)
            with Image.open(BytesIO(reference)) as rgb:
                self.assertEqual(rgb.mode, 'RGB')
                self.assertFalse(rgb.getexif())
            (output / 'trajectory.jsonl').write_text(
                '{"event":"start","position_ned_m":[0,0,-1]}\n{"event":"final","position_ned_m":[0,0,-1]}\n')
            return dict(status='stop', start_position_ned_m=[0, 0, -1], position_ned_m=[0, 0, -1])
        modules = {'lightning_vln.core.image_goal.agent': Mock(run_image_goal=navigate)}
        with patch.object(adapter, 'AirSimWorld', return_value=world), patch.dict(sys.modules, modules):
            metrics = adapter.run(launcher.configure(self.path), self.output)
        world.close.assert_called_once()
        return metrics

    def test_scoring_and_inputs_are_separate(self):
        self.assertNotIn('instruction', adapter.tasks(launcher.configure(self.path))[0])
        metrics = self.simulate()
        self.assertEqual(metrics['sr'], 1)
        self.assertEqual(metrics['ne_m'], 5)
        self.assertIsNone(metrics['spl'])
        self.assertFalse(metrics['official_comparable'])
        result = core.read(self.output / 'episode_0000/evaluation.json')
        self.assertEqual(result['success_distance_m'], 5.0)
        self.assertEqual(result['metric_protocol'], adapter.PROTOCOL)
        self.assertNotIn('diagnostic_15m', result)

    def test_collision_blocks_success_and_oracle(self):
        metrics = self.simulate(contact=True)
        self.assertEqual((metrics['sr'], metrics['osr'], metrics['collisions']), (0, 0, 1))

    def test_manual_image_has_no_fake_metrics(self):
        self.cfg.pop('dataset')
        core.save(self.path, dict(self.cfg, goal_image=self.image.name))
        self.assertNotIn('sr', self.simulate())
        self.assertFalse((self.output / 'episode_0000/evaluation.json').exists())
