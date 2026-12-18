"""用记录回放验证飞行开销、离线复核分母与实验隔离。"""
import json
from pathlib import Path
import tempfile
import unittest

from lightning_vln.adapters.uavon.image_goal_metrics import episode_diagnostics, review_results


def write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def log(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


class ImageGoalMetricsTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.results = Path(root.name) / 'results'
        self.results.mkdir()
        self.labels = self.results.parent / 'labels.json'

    def add(self, number, ids, *, collision=False, score=True):
        folder = self.results / f'episode_{number:04d}'
        folder.mkdir()
        write(folder / 'summary.json', dict(episode_id=str(number), decisions=4, travel_m=6,
                                            status='collision' if collision else 'stop',
                                            bound_instance_id=ids[-1] if ids else None,
                                            metric_protocol='uavon_image_goal_5m_v1'))
        if score:
            write(folder / 'evaluation.json', dict(metric_protocol='uavon_image_goal_5m_v1', success_distance_m=5,
                                                   success=not collision, oracle_success=not collision,
                                                   ne_m=3, spl=None if collision else .75, sampled_path_length_m=6.3))
        log(folder / 'decisions.jsonl', [
            dict(decision=dict(action='observe'), execution=dict(status='blocked', travel_m=.5)),
            dict(decision=dict(action='observe'), execution=dict(status='reached', travel_m=1.5)),
            dict(decision=None, execution=dict(status='invalid_decision_or_depth')),
            dict(decision=dict(action='approach'), execution=dict(status='reached', travel_m=4)),
        ])
        if ids:
            log(folder / 'tools.jsonl', [dict(iteration=i, event='binding', current_id=key, candidates=[1, 9, i + 1])
                                         for i, key in enumerate(ids)])
        return folder

    def test_no_proxy_accuracy_from_distance_or_changed_id(self):
        directory = self.add(0, [1, 2, None, 2, 3])
        diag = episode_diagnostics(directory)
        self.assertEqual(diag['observe_travel_m'], 2)
        self.assertEqual(diag['observe_actions'], 2)
        self.assertEqual(diag['observe_arrivals'], 1)
        self.assertEqual(diag['rebindings'], 2)
        metrics = review_results(self.results)['metrics']
        self.assertEqual(metrics['observation_frequency'], .5)
        self.assertEqual(metrics['mean_observe_travel_m'], 2)
        self.assertEqual(metrics['sr'], 1.)
        self.assertEqual(metrics['spl'], .75)
        for field, count in metrics['denominators'].items():
            self.assertIsNone(metrics[field])
            self.assertEqual(count, 0)

    def test_explicit_review_and_conditional_denominators(self):
        self.add(0, [1, 2, 2])
        self.add(1, [1, 1, 3], collision=True)
        self.add(2, [1, None, 3])
        self.add(3, [1, 2, 3])
        report = review_results(self.results)
        template = report['template']
        for episode, missing, labels in zip(template['episodes'], [True, False, False, True],
                                            [[False, True, True], [True, None, False],
                                             [False, None, False], [False, None, None]]):
            episode['initially_missing'] = missing
            for binding, correct in zip(episode['bindings'], labels):
                binding['correct'] = correct
        write(self.labels, template)
        metrics = review_results(self.results, self.labels)['metrics']
        self.assertEqual(metrics['initial_id_accuracy'], .25)
        self.assertEqual(metrics['final_id_accuracy'], 1 / 3)
        self.assertEqual(metrics['correction_rate'], .5)
        self.assertEqual(metrics['missed_target_recovery_rate'], 1)
        self.assertEqual(metrics['incorrect_rebinding_rate'], 2 / 3)
        self.assertEqual(metrics['denominators']['correction_rate'], 2)
        self.assertEqual(metrics['denominators']['missed_target_recovery_rate'], 1)
        self.assertEqual(metrics['collision_rate'], .25)
        self.assertEqual(metrics['osr'], .75)
        self.assertEqual(metrics['ne_m'], 3)
        self.assertIsNone(metrics['spl'])

    def test_labels_cannot_leak_across_logs_or_change_identity(self):
        directory = self.add(0, [1, 2])
        for key, value in [('episode_id', 'missing'), ('initial_candidates', []), ('initially_missing', 1),
                           ('trace_sha256', 'wrong'), ('bindings', [])]:
            with self.subTest(key=key):
                template = review_results(self.results)['template']
                template['episodes'][0][key] = value
                write(self.labels, template)
                with self.assertRaises(ValueError):
                    review_results(self.results, self.labels)
        write(self.labels, review_results(self.results)['template'])
        with (directory / 'tools.jsonl').open('a') as trace:
            trace.write('{"event":"audit"}\n')
        with self.assertRaisesRegex(ValueError, '日志'):
            review_results(self.results, self.labels)

    def test_manual_without_map_or_truth_and_final_defer(self):
        self.add(0, [], score=False)
        directory = self.add(1, [1], score=False)
        with (directory / 'tools.jsonl').open('a') as trace:
            trace.write('{"event":"tool_result","iteration":0,"action":"defer"}\n')
        write(directory / 'summary.json', dict(episode_id='1', status='decision_limit', bound_instance_id=None))
        report = review_results(self.results)
        self.assertIsNone(report['metrics']['sr'])
        self.assertIsNone(report['rows'][1]['final_id'])
        self.assertEqual(report['template']['episodes'][0]['bindings'], [])
        report['template']['episodes'][1]['bindings'][-1]['correct'] = True
        write(self.labels, report['template'])
        with self.assertRaisesRegex(ValueError, '未绑定'):
            review_results(self.results, self.labels)

    def test_incomplete_or_wrong_protocol(self):
        with self.assertRaises(ValueError):
            review_results(self.results)
        directory = self.add(0, [1])
        write(directory / 'evaluation.json', dict(success_distance_m=20))
        with self.assertRaisesRegex(ValueError, '五米'):
            review_results(self.results)
        (directory / 'evaluation.json').unlink()
        write(self.results / 'summary.json', dict(total_finished=2))
        with self.assertRaisesRegex(ValueError, '回合数量'):
            review_results(self.results)
