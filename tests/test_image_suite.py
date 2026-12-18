"""Image-Goal 对照配置与配对航程统计。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from lightning_vln.adapters.uavon.evaluation import score_episode
from lightning_vln.adapters.uavon.image_goal import PROTOCOL
from lightning_vln.core.image_goal.variants import VARIANTS
from portable_experiments import core, image_goal
from portable_experiments.image_suite import compare_runs, generate_suite


class ImageSuiteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = self.root / 'config.json'
        self.cfg = dict(schema=1, benchmark='uavon-image-goal', model='local', scene='test', dataset='tasks.json')
        self.task = dict(map_name='test', episode_id='A', goal_image='goal.jpg', pose=[0, 0, -1],
                         start_pose=dict(start_position=[0, 0, -1], start_quaternionr=[0, 0, 0, 1]))
        Image.new('RGB', (8, 8), 'white').save(self.root / 'goal.jpg')
        core.save(self.root / 'tasks.json', [self.task])

    def test_generate_resolves_inputs_without_requiring_installed_assets(self):
        core.save(self.config, dict(self.cfg, sam_checkpoint='weights/sam.pth', dataset='missing.json'))
        output = self.root / 'suite'
        report = generate_suite(self.config, output)
        self.assertEqual(report, core.read(output / 'suite.json'))
        self.assertFalse(report['gpu_started'])
        groups = report['experiments']
        self.assertEqual(list(groups), list(VARIANTS))
        self.assertEqual(len(groups), len({v['output'] for v in groups.values()}))
        for key, entry in groups.items():
            self.assertFalse(Path(entry['output']).exists())
            cfg = image_goal.configure(Path(entry['config']), check_weights=False)
            self.assertEqual(cfg['variant'], key)
            self.assertEqual(cfg['dataset'], str(self.root / 'missing.json'))
            expected = str(self.root / 'weights/sam.pth') if VARIANTS[key].mapping else None
            self.assertEqual(cfg['sam_checkpoint'], expected)
        with self.assertRaises(FileExistsError):
            generate_suite(self.config, output)
        core.save(self.root / 'frozen-run/portable-contract.json', {})
        with self.assertRaises(ValueError):
            generate_suite(self.config, self.root / 'frozen-run/suite')

    def finished(self, name, variant, *, detour=0, offset=0, status='stop', **params):
        core.save(self.config, dict(self.cfg, variant=variant, **params))
        output = self.root / name
        with patch.object(image_goal, 'verify_bundle'):
            image_goal.command('image-prepare', self.config, output)
        path = output / 'results/episode_0000'
        path.mkdir(parents=True)
        start = [offset, 0, -1]
        rows = [dict(event='start', position_ned_m=start),
                dict(event='decision_end', position_ned_m=[offset, detour, -1]),
                dict(event='final', position_ned_m=start)]
        (path / 'trajectory.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = dict(status=status, episode_id='A', start_position_ned_m=start, position_ned_m=start)
        scores = score_episode(self.task, path, summary, threshold=5)
        core.save(path / 'summary.json', dict(summary, **scores) | dict(metric_protocol=PROTOCOL))
        core.save(output / 'results/summary.json', dict(total_finished=1, metric_protocol=PROTOCOL))
        return output

    def test_signed_difference_uses_sampled_path_and_includes_failures(self):
        baseline = self.finished('a', 'baseline', detour=3)
        other = self.finished('b', 'full', detour=1, offset=0.1, status='collision')
        before = core.files(other)
        result = compare_runs(baseline, other)
        self.assertEqual(core.files(other), before)
        self.assertEqual(result['paired_episodes'], 1)
        self.assertEqual(result['mean_additional_flight_m'], -4)
        self.assertEqual(result['episodes'][0]['start_difference_m'], 0.1)
        self.assertEqual(result['baseline']['sr'], 1)
        self.assertEqual(result['other']['sr'], 0)
        self.assertEqual(result['other']['collision_rate'], 1)
        self.assertIsNone(result['other']['spl'])

    def test_reject_mixed_budgets_incomplete_runs_and_wrong_start(self):
        original = self.finished('a', 'baseline')
        for other in [self.finished('b', 'full', decisions=42), self.finished('c', 'full', offset=2)]:
            with self.assertRaises(ValueError):
                compare_runs(original, other)
        incomplete = self.finished('d', 'full')
        core.save(incomplete / 'results/summary.json', dict(total_finished=2, metric_protocol=PROTOCOL))
        with self.assertRaises(ValueError):
            compare_runs(original, incomplete)

    def test_reject_changed_images_across_different_dataset_locations(self):
        original = self.finished('a', 'baseline')
        core.save(self.root / 'replica/tasks.json', [self.task])
        Image.new('RGB', (8, 8), 'blue').save(self.root / 'replica/goal.jpg')
        other = self.finished('b', 'full', dataset='replica/tasks.json')
        with self.assertRaises(ValueError):
            compare_runs(original, other)
