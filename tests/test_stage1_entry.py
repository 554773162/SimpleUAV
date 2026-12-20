"""Stage 1 单独准备、运行和结算，不依赖目标真值与实例建图。"""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from lightning_vln.adapters.uavon import image_goal as adapter
from lightning_vln.core.image_goal.variants import VARIANTS
from portable_experiments import core, image_goal as launcher, image_suite


class Stage1EntryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = self.root / 'stage1.json'
        self.cfg = core.read(core.REPO / 'configs/experiments/image-stage1.example.json')
        self.output = self.root / 'run'
        self.image = self.root / 'ref.jpg'
        metadata = Image.Exif()
        metadata[270] = 'private-instance'
        Image.new('RGB', (16, 16), 'blue').save(self.image, exif=metadata)
        task = dict(map_name=self.cfg['scene'], episode_id=0, goal_image=self.image.name,
                    start_pose=dict(start_position=[0, 0, -5], start_quaternionr=[0, 0, 0, 1]))
        core.save(self.config, self.cfg)
        core.save(self.root / 'tasks.json', [task, dict(task, episode_id=1, pose='ignored', info='ignored')])

    def test_ignores_target_annotations_and_rejects_navigation_settings(self):
        self.assertNotIn('stage1', VARIANTS)
        cfg = launcher.configure(self.config)
        self.assertEqual(cfg['stage1_search'], 'v3')
        rows = adapter.tasks(cfg)
        for row in rows:
            self.assertEqual(set(row), {'position', 'quaternion', 'episode_id', 'goal_image'})
        for field in (dict(mapping_backend='rgbd'), dict(sam_checkpoint='missing.pth'),
                      dict(ref_fov=100), dict(alignment_budget=1), dict(tool_mode='other')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                core.save(self.config, self.cfg | field)
                launcher.configure(self.config)
        del self.cfg['dataset']
        core.save(self.config, dict(self.cfg, goal_image=self.image.name, tool_mode='function_calling'))
        checked = launcher.command('image-check', self.config, None)
        self.assertEqual(checked['transports'], {'stage1': 'function_calling'})
        self.assertEqual(checked['expected'], 1)

    def test_search_mode_is_stage1_only(self):
        for variant, search in [('stage1', None), ('stage1', 'unknown'), ('stage1', ['v1']),
                                ('full', 'v1'), ('baseline', 'v1_then_observe')]:
            with self.subTest(variant=variant, search=search), self.assertRaisesRegex(ValueError, 'stage1_search'):
                core.save(self.config, dict(self.cfg, variant=variant, stage1_search=search))
                launcher.configure(self.config)

    def test_observation_and_motion_switches_are_independent_and_frozen(self):
        example = core.read(core.REPO / 'configs/experiments/image-stage1-split.example.json')
        self.assertEqual(example, dict(self.cfg, stage1_search='v1_then_observe',
                                       split_observation=True, scale_motion=True))
        for raw, scale in [(False, False), (True, False), (False, True), (True, True)]:
            flags = dict(split_observation=raw, scale_motion=scale)
            core.save(self.config, dict(example, **flags))
            root = self.root / f'{raw}-{scale}'
            checked = launcher.command('image-check', self.config, None)
            prepared = launcher.command('image-prepare', self.config, root)
            frozen = launcher.verified_snapshot(root)
            world = Mock(last_prepare={})
            world.collided.return_value = False
            world.collision_record.return_value = dict(spawn_collision=False, collision_phase=None)
            with (patch.object(launcher, 'REPO', frozen), patch.object(adapter, 'AirSimWorld', return_value=world),
                  patch('lightning_vln.core.image_goal.stage1.run_stage1',
                        side_effect=lambda *a, **kw: dict(status='decision_limit')) as navigate):
                result = launcher.command('image-run', None, root)
            self.assertEqual(navigate.call_args.kwargs, dict(search='v1_then_observe',
                             **{k: v for k, v in flags.items() if v}))
            for record in (checked, prepared, core.read(frozen / 'config.json'), result,
                           core.read(root / 'results/episode_0000/summary.json')):
                self.assertEqual({k: record[k] for k in flags}, flags)
        for name in ('split_observation', 'scale_motion'):
            for changes in ({name: 1}, {name: 'false'}, {name: True, 'stage1_search': 'v1'},
                            {name: True, 'variant': 'full'}):
                core.save(self.config, self.cfg | changes)
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, name):
                    launcher.configure(self.config)

    def test_search_examples_are_paired_and_frozen(self):
        for suffix, search in [('v1', 'v1'), ('v1-observe', 'v1_then_observe')]:
            with self.subTest(search=search):
                path = core.REPO / f'configs/experiments/image-stage1-{suffix}.example.json'
                example = core.read(path)
                self.assertEqual(example, dict(self.cfg, stage1_search=search, tool_mode='function_calling'))
                core.save(self.config, example)
                root = self.root / search
                self.assertEqual(launcher.command('image-check', self.config, None)['stage1_search'], search)
                prepared = launcher.command('image-prepare', self.config, root)
                self.assertEqual(prepared['stage1_search'], search)
                frozen = launcher.verified_snapshot(root)
                self.assertEqual(core.read(frozen / 'config.json')['stage1_search'], search)
                self.assertTrue((frozen / 'scripts/stage1_replay.py').is_file())
                world = Mock(last_prepare={})
                world.collided.return_value = False
                world.collision_record.return_value = dict(spawn_collision=False, collision_phase=None)
                navigate = Mock(side_effect=lambda *a, **kw: dict(status='decision_limit'))
                modules = {'lightning_vln.core.image_goal.stage1': SimpleNamespace(run_stage1=navigate)}
                with (patch.object(launcher, 'REPO', frozen), patch.object(adapter, 'AirSimWorld', return_value=world),
                      patch.dict(sys.modules, modules)):
                    result = launcher.command('image-run', None, root)
                self.assertEqual(navigate.call_count, 2)
                for call in navigate.call_args_list:
                    self.assertEqual(call.kwargs, dict(search=search))
                    self.assertEqual(call.args[1].image_goal_tool_mode, 'function_calling')
                self.assertEqual(result['stage1_search'], search)
                summary = core.read(root / 'results/episode_0000/summary.json')
                self.assertEqual(summary['stage1_search'], search)
                self.assertEqual(result['declared_alignments'], 0)
                self.assertNotIn('sr', result)

    def test_prepare_run_and_exclude_from_instance_metrics(self):
        with patch.object(adapter, 'AirSimWorld') as constructor:
            checked = launcher.command('image-prepare', self.config, self.output)
            constructor.assert_not_called()
        self.assertEqual(checked['metric_protocol'], adapter.STAGE1_PROTOCOL)
        self.assertEqual(checked['stage1_search'], 'v3')
        for key in ('mapping_backend', 'appearance', 'segmentation'):
            self.assertEqual(checked[key], 'none')
        frozen = launcher.verified_snapshot(self.output)
        self.assertTrue((frozen / "scripts/stage1_review.py").is_file())
        world = Mock(last_prepare={})
        world.collided.side_effect = [False, True]
        world.collision_record.side_effect = [dict(spawn_collision=False, collision_phase=phase)
                                              for phase in (None, 'navigation')]

        def navigate(sim, model, reference, episode, limits):
            self.assertIs(sim, world)
            self.assertEqual(model.image_goal_tool_mode, 'json_schema')
            self.assertEqual(limits.decisions, self.cfg['decisions'])
            self.assertNotIn(b'private-instance', reference)
            self.assertEqual(reference, (episode / 'reference.jpg').read_bytes())
            return dict(status='aligned', decisions=3, alignment=dict(iteration=2, camera='front'))

        modules = {'lightning_vln.core.image_goal.stage1': SimpleNamespace(run_stage1=navigate)}
        with (patch.object(launcher, 'REPO', frozen), patch.object(adapter, 'AirSimWorld', return_value=world),
              patch.dict(sys.modules, modules), patch.object(adapter, 'score_episode') as score,
              patch.object(adapter, 'episode_diagnostics') as diagnose,
              patch.object(adapter, 'navigation_metrics') as metrics):
            result = launcher.command('image-run', None, self.output)
            score.assert_not_called()
            diagnose.assert_not_called()
            metrics.assert_not_called()
            with self.assertRaises(FileExistsError):
                launcher.command('image-run', None, self.output)
        world.close.assert_called_once()
        results = self.output / 'results'
        self.assertEqual(result, core.read(results / 'summary.json'))
        self.assertEqual(result['transports'], {'stage1': 'json_schema'})
        self.assertEqual(result['stage1_search'], 'v3')
        self.assertEqual(result['total_finished'], 2)
        self.assertEqual((result['declared_alignments'], result['collisions']), (1, 1))
        self.assertNotIn('sr', result)
        for i, status in enumerate(('aligned', 'collision')):
            directory = results / f'episode_{i:04d}'
            summary = core.read(directory / 'summary.json')
            self.assertEqual(summary['status'], status)
            self.assertEqual(summary['metric_protocol'], adapter.STAGE1_PROTOCOL)
            if status == 'collision':
                self.assertIsNone(summary['alignment'])
            self.assertNotIn('success', summary)
            self.assertFalse((directory / 'evaluation.json').exists())
        with self.assertRaisesRegex(ValueError, 'stage1'):
            image_suite.report(SimpleNamespace(action='image-review', config=None, output=self.output))
        with self.assertRaisesRegex(ValueError, 'stage1'):
            image_suite.compare_runs(self.output, self.root / 'other')
