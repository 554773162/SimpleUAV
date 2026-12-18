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
                      dict(scene_window=0), dict(search_budget=False), dict(variant='other'), dict(variant=[]), dict(tool_mode='auto')):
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

    def test_no_map_group_does_not_check_or_load_unused_weights(self):
        self.cfg.update(variant='viewpoint_only', mapping_backend='sam_conceptgraphs',
                        sam_checkpoint='not-installed.pth', clip_checkpoint='not-installed.bin')
        core.save(self.path, self.cfg)
        with patch.object(launcher, 'verify_bundle'), patch('lightning_vln.core.image_goal.mapping.sam_segmenter') as load:
            report = launcher.command('image-check', self.path, None)
            metrics = self.simulate()
            load.assert_not_called()
        self.assertEqual(report['variant'], 'viewpoint_only')
        for item in (report, metrics):
            self.assertEqual((item['mapping_backend'], item['appearance']), ('none', 'none'))
        self.assertEqual(metrics['collision_rate'], 0.)
        self.assertIsNone(metrics['observation_frequency'])

    def test_backend_configuration_and_migration(self):
        self.assertEqual(launcher.configure(self.path)['mapping_backend'], 'rgbd')
        (self.base / 'weights.pth').write_bytes(b'sam')
        core.save(self.path, dict(self.cfg, sam_checkpoint='weights.pth'))
        inferred = launcher.configure(self.path)
        self.assertEqual(inferred['mapping_backend'], 'sam_conceptgraphs')
        self.assertEqual(inferred['sam_checkpoint'], str(self.base / 'weights.pth'))
        for field, error in (
            (dict(min_baseline_deg=25), '请删除 min_baseline_deg'),
            (dict(mapping_backend='unknown'), 'mapping_backend'),
            (dict(mapping_backend='sam_conceptgraphs'), 'sam_checkpoint'),
            (dict(mapping_backend='sam_conceptgraphs', sam_checkpoint='absent.pth'), 'sam_checkpoint'),
            (dict(mapping_backend='rgbd', sam_checkpoint='weights.pth'), 'rgbd'),
            (dict(clip_checkpoint='weights.pth'), 'clip_checkpoint'),
            (dict(sam_checkpoint='weights.pth', clip_checkpoint='absent.bin'), 'clip_checkpoint'),
            (dict(sam_checkpoint='weights.pth', clip_checkpoint='.'), 'clip_checkpoint'),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                core.save(self.path, self.cfg | field)
                launcher.configure(self.path)

    def test_sam_clip_dependencies_and_weight_checksums(self):
        sam = self.base / 'sam.pth'
        clip = self.base / 'clip.bin'
        sam.write_bytes(b'sam')
        clip.write_bytes(b'clip')
        core.save(self.path, dict(self.cfg, mapping_backend='sam_conceptgraphs',
                                 sam_checkpoint=sam.name, clip_checkpoint=clip.name))
        with patch.object(launcher, 'verify_bundle'), patch.object(launcher, 'find_spec') as probe:
            probe.side_effect = lambda name: None if name == 'open_clip' else object()
            with self.assertRaisesRegex(ValueError, 'open_clip'):
                launcher.command('image-check', self.path, None)
            probe.side_effect = None
            report = launcher.command('image-prepare', self.path, self.output)
        self.assertEqual(report['mapping_backend'], 'sam_conceptgraphs')
        self.assertEqual(report['appearance'], 'openclip_vit_h_14')
        inputs = core.read(self.output / 'portable-contract.json')['inputs']
        for weight in (sam, clip):
            self.assertEqual(inputs[str(weight)], launcher.checksum(weight))
            contents = weight.read_bytes()
            weight.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, '模型权重已被修改'):
                launcher.verified_snapshot(self.output)
            weight.write_bytes(contents)
        launcher.verified_snapshot(self.output)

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

    def simulate(self, contact=False, segmenter=None):
        world = Mock(last_prepare={})
        world.collided.return_value = contact
        world.collision_record.return_value = dict(spawn_collision=contact,
                                                  collision_phase='spawn' if contact else None)
        def navigate(w, model, reference, output, limits, **kwargs):
            self.assertIs(w, world)
            self.assertEqual(limits.stop_distance, 5.0)
            self.assertIsNone(model.goal_image)
            self.assertFalse(model.current_target_evidence)
            self.assertEqual(set(kwargs), {'variant', 'segmenter', 'ref_fov', 'alignment_budget',
                                           'verification_budget', 'scene_window', 'search_budget'})
            self.assertEqual(kwargs['variant'], self.cfg.get('variant', 'full'))
            self.assertIs(kwargs['segmenter'], segmenter)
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

    def test_runtime_selects_sam_and_preserves_backend_in_metrics(self):
        sam = self.base / 'sam.pth'
        clip = self.base / 'clip.bin'
        sam.write_bytes(b'sam')
        clip.write_bytes(b'clip')
        core.save(self.path, dict(self.cfg, sam_checkpoint=sam.name, clip_checkpoint=clip.name,
                                 mapping_backend='sam_conceptgraphs', sam_device='cpu'))
        with patch('lightning_vln.core.image_goal.mapping.sam_segmenter') as load:
            metrics = self.simulate(segmenter=load.return_value)
        load.assert_called_once_with(str(sam), device='cpu', clip_checkpoint=str(clip))
        for result in (metrics, core.read(self.output / 'episode_0000/summary.json')):
            self.assertEqual(result['mapping_backend'], 'sam_conceptgraphs')
            self.assertEqual(result['appearance'], 'openclip_vit_h_14')
        self.assertFalse(metrics['official_comparable'])

    def test_scoring_and_inputs_are_separate(self):
        self.assertNotIn('instruction', adapter.tasks(launcher.configure(self.path))[0])
        metrics = self.simulate()
        self.assertEqual(metrics['sr'], 1)
        self.assertEqual(metrics['ne_m'], 5)
        self.assertIsNone(metrics['spl'])
        self.assertFalse(metrics['official_comparable'])
        self.assertEqual((metrics['mapping_backend'], metrics['appearance']), ('rgbd', 'rgb_histogram'))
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
