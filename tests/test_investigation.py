"""持续调查的请求、真实航点生成、预算、反馈及完整导航交接。仅替换 HTTP 和仿真。"""
import json
import math
from pathlib import Path
from io import BytesIO

from PIL import Image
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lightning_vln.adapters.uavon import image_goal
from lightning_vln.core.agent import Limits
from lightning_vln.core.image_goal.agent import run_image_goal
from lightning_vln.core.image_goal.investigation import InvestigationPolicy, ObservationDecision
from lightning_vln.core.image_goal.marks import render_marks
from lightning_vln.core.image_goal.observation_goals import Frame, Support, construct
from lightning_vln.core.image_goal.stage1 import run_stage1
from lightning_vln.core.vlm import VLM
from portable_experiments import core, image_goal as launcher
from stage1_replay import replay
from stage1_review import PAGE, _alignment_options
from test_image_replay import StationaryWorld
from test_stage1_policy import World


def report(update='initial', *, camera='left', align='none', remember='keep'):
    leads = [] if camera is None else [dict(camera=camera, xy=[500, 500], evidence='两段边界',
                                           question='能否同时入镜')]
    return dict(update=update, comparison='整图对应关系', actual_change='' if update == 'initial' else '现场实拍对照结果',
                observed_camera='none' if update == 'initial' else 'front',
                question='整体范围是否一致', leads=leads, remember=remember, aligned_camera=align)


def pick(purpose, actions=1, task=None):
    def choose(state):
        choice = next(k for k, v in state['options'].items() if v.get('purpose') == purpose
                      and v['actions'] == actions and (not task or v['task'] == task))
        return dict(choice=choice, expected='观察相对位置', reason='比较两个角度')
    return choose


ALIGN = dict(choice='ALIGN(front)', expected='', reason='当轮整图匹配')


def logs(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.world = World()
        self.ref = self.world.frames['front'][0]
        self.calls = []
        self.prompts = []

    def http(self, *plan):
        replies = iter(plan)

        def answer(request):
            body = json.loads(request.data)
            self.prompts.append(body['messages'][0]['content'])
            content = body['messages'][1]['content']
            state = json.loads(content[0]['text'])
            self.assertNotIn('private-episode', str(body))
            self.assertNotIn('true_name', str(body))
            self.calls.append((state, content))
            reply = next(replies)
            reply = reply(state) if callable(reply) else reply
            args = json.dumps(reply)
            if 'tools' in body:
                fn, = body['tools']
                name = fn['function']['name']
                self.assertIn(name, ('compare_views', 'select_goal'))
                self.assertEqual(set(fn['function']['parameters']['required']), set(reply))
                call = dict(id='q', type='function', function=dict(name=name, arguments=args))
                response = dict(finish_reason='tool_calls', message=dict(tool_calls=[call]))
            else:
                response = dict(finish_reason='stop', message=dict(content=args))
            return dict(choices=[response])
        return answer

    def play(self, plan, count, mode='json_schema'):
        model = VLM('http://localhost/v1', 'test', self.root / 'model.jsonl', image_goal_tool_mode=mode)
        with patch.object(model, '_http_json', side_effect=self.http(*plan)):
            return run_stage1(self.world, model, self.ref, self.root, Limits(decisions=count),
                              search='investigation')

    def test_unmeasured_ray_blind_arrival_and_aimed_alternative(self):
        obs = self.world.observe()
        obs.views['left'].depth.fill(285.)
        support = Support.measure(Frame(0, 'left', obs.views['left'], obs.position, 0.), [500, 500])
        self.assertIsNone(support.point)
        _, marks, rows, _ = construct(obs, {'one': support}, None, [], Limits(), [], 1, 3, False)
        self.assertTrue({r['mark'] for r in rows if r['mark']} <= {m['waypoint_id'] for m in marks})
        direct = next(r for r in rows if r['purpose'] == 'expand' and not r['in_fov'] and r['actions'] == 1)
        aimed = next(r for r in rows if r['mark'] == direct['mark'] and r['actions'] == 2)
        self.assertIn('front', aimed['in_fov'])
        self.assertNotIn('range_m', aimed)
        self.assertNotIn('scale_ratio', aimed)
        self.assertEqual(aimed['basis'], 'bearing_only')
        self.assertEqual(aimed['delta_ned_m'], direct['delta_ned_m'])

    def test_readout_points_leave_flight_choices_and_raw_views_unchanged(self):
        obs = self.world.observe()
        view = obs.views['left']
        raw = view.rgb
        target = Support.measure(Frame(0, 'left', view, obs.position, 0.), [300, 200])
        images, marks, rows, _ = construct(obs, {'L0.0': target}, None, [], Limits(), [], 1, 1, False)
        plain, rendered = render_marks(obs, marks)
        self.assertEqual(marks, rendered)
        for row in rows:
            if row['mark']:
                self.assertIn(row['mark_camera'], obs.views)
                self.assertEqual(row['forward_m'], row['delta_ned_m'][0])
                self.assertEqual(row['right_m'], row['delta_ned_m'][1])
        self.assertNotEqual(dict(images)['当前相机 left'], dict(plain)['当前相机 left'])
        self.assertEqual(dict(images)['当前相机 front'], dict(plain)['当前相机 front'])
        self.assertEqual(view.rgb, raw)
        self.assertTrue(any(r.get('basis') == 'measured_surface' and 'scale_ratio' in r for r in rows))
        # 历史像素不应落在下一次同名相机的新图上。
        later = self.world.observe()
        images, marks, _, _ = construct(later, {'I0': target}, None, [], Limits(), [], 1, 1, False)
        self.assertEqual(images, render_marks(later, marks)[0])

    def test_center_mark_cannot_hide_source_patch_and_right_camera(self):
        obs = self.world.observe()
        view = obs.views['right']
        support = Support.measure(Frame(0, 'right', view, obs.position, 0.), [500, 500])
        images, _, rows, _ = construct(obs, {'L0.1': support}, None, [], Limits(), [], 1, 4, False)
        with Image.open(BytesIO(dict(images)['当前相机 right'])) as marked:
            self.assertGreater(marked.height, marked.width)
        self.assertTrue(any(r.get('mark_camera') == 'right' and r['right_m'] > 0 for r in rows))

    def test_full_never_falls_back_to_memory_or_alignment_budget(self):
        model = VLM('http://localhost/v1', 'test', self.root / 'model.jsonl')
        plan = [report(remember='left'), pick('scan'), report('continue'), pick('scan')]
        with patch.object(model, '_http_json', side_effect=self.http(*plan)):
            summary = run_image_goal(self.world, model, self.ref, self.root, Limits(decisions=2),
                                     alignment_budget=1, stage1_search='investigation')
        self.assertEqual(summary['status'], 'decision_limit')
        self.assertIsNone(summary['alignment'])
        self.assertFalse(summary['alignment_fallback'])
        self.assertEqual(summary['mapped_frames'], 0)
        self.assertEqual(summary['calibration_revisions'], 0)
        self.assertFalse((self.root/'instance-map.json').exists())

    def test_turn_consumes_budget_and_review_gets_actual_results(self):
        plan = [report(remember='left'), pick('expand', 2), report('resolved', align='front'), ALIGN]
        summary = self.play(plan, 3, 'function_calling')
        self.assertEqual(summary['status'], 'aligned')
        self.assertEqual(summary['stage1_requests'], 4)
        self.assertEqual(summary['alignment'], dict(iteration=2, camera='front'))
        self.assertEqual(_alignment_options(self.root, summary), {(2, 'front')})
        before, after = self.calls[0][0], self.calls[2][0]
        self.assertIsNone(before['active'])
        self.assertEqual(after['active']['id'], 'I0')
        self.assertEqual(after['active']['expected'], '观察相对位置')
        self.assertEqual([v['status'] for v in after['execution']], ['reached', 'scan_turned'])
        self.assertIn('observed_yaw_deg', after['execution'][1])
        self.assertGreater(after['execution'][0]['commands'], 0)
        self.assertEqual(sum(c['type'] == 'image_url' for c in self.calls[2][1]), 6)
        self.assertTrue(all(o.get('actions', 1) == 1 for o in self.calls[3][0]['options'].values()))
        self.assertEqual([e['decision']['action'] for e in logs(self.root/'decisions.jsonl')],
                         ['move', 'scan', 'align'])

    def test_persist_revise_revoke_without_forcing_landmark(self):
        self.play([report(), pick('reorient'), report('continue', camera=None), pick('change_view', task='I0'),
                   report('revise', camera='right'), pick('reorient', task='L2.0'),
                   report('abandon', camera=None), pick('scan')], 4)
        selected = [e['task'] for e in logs(self.root/'investigations.jsonl') if e['event'] == 'selected']
        self.assertEqual([s['id'] for s in selected], ['I0', 'I0', 'I0', 'I3'])
        self.assertEqual(selected[2]['source']['camera'], 'right')
        self.assertEqual(selected[2]['attempts'], 3)
        self.assertEqual(self.calls[-2][0]['active']['last_observation'], '现场实拍对照结果')
        self.assertEqual(set(self.calls[-1][0]['tasks']), {'search'})
        self.assertIsNone(selected[-1]['source'])
        self.assertEqual(len(self.calls), 8)

    def test_depth_protection_before_translation_cancels_followup(self):
        self.world.blocked = True
        self.play([report(), pick('expand', 2), report('continue', camera=None), pick('scan')], 2)
        feedback, = self.calls[2][0]['execution']
        self.assertEqual(feedback['commands'], 0)
        self.assertFalse(feedback['turn_pending'])
        self.assertNotEqual(feedback['status'], 'reached')
        self.assertEqual(feedback['delta_ned_m'], [0., 0., 0.])

    def test_partial_move_turns_once_from_actual_position_and_keeps_depth_stop(self):
        # 让真实短段控制器先平移，再让控制帧丢失深度。侧移使计划终点与实到位置的回看角不同。
        advance = self.world.advance

        def interrupt(velocity, seconds):
            advance(velocity, seconds)
            if move.call_count == 4:
                self.world.blocked = True

        with (patch.object(self.world, 'advance', side_effect=interrupt) as move,
              patch('lightning_vln.core.image_goal.investigation.construct', wraps=construct) as goals):
            summary = self.play([report(), pick('change_view', 2), report('resolved', align='front'), ALIGN], 3)
        self.assertEqual(move.call_count, 4)
        self.assertEqual(summary['stage1_requests'], 4)
        self.assertFalse(summary['arrival_turn_pending'])
        steps = logs(self.root / 'decisions.jsonl')
        self.assertEqual([s['decision']['action'] for s in steps], ['move', 'scan', 'align'])
        first, turn, _ = steps
        self.assertEqual(first['execution']['status'], 'unobserved_or_near_obstacle')
        self.assertAlmostEqual(first['execution']['displacement_m'], .8)
        self.assertIsNone(turn['decision']['xyz'])
        self.assertEqual(turn['execution']['travel_m'], 0.)
        state = self.calls[2][0]
        self.assertEqual([e['status'] for e in state['execution']], ['unobserved_or_near_obstacle', 'scan_turned'])
        self.assertTrue(state['execution'][0]['turn_pending'])
        self.assertTrue(goals.call_args.kwargs['interrupted'])
        north, east, _ = state['active']['source']['surface_ned_m']
        x, y, _ = first['execution']['position_ned_m']
        expected = math.degrees(math.atan2(east-y, north-x))
        self.assertAlmostEqual(turn['decision']['arrival_yaw_deg'], expected, delta=.01)
        self.assertNotAlmostEqual(turn['decision']['arrival_yaw_deg'], first['decision']['arrival_yaw_deg'])

    def test_only_preselected_lookback_after_commanded_depth_limited_motion(self):
        obs = self.world.observe()
        limits = Limits(decisions=2, arrival=.75)
        for status, commands, distance, actions, purpose, pending in (
            ('blocked', 4, .8, 2, 'expand', True),
            ('blocked', 0, .8, 2, 'expand', False),  # 偏航或制动漂移
            ('blocked', 4, .75, 2, 'expand', False),
            ('blocked', 4, .8, 1, 'expand', False),
            ('blocked', 4, .8, 2, 'revisit', False),
            ('motion_timeout', 4, .8, 2, 'expand', False),
            ('collision', 4, .8, 2, 'expand', False),
            ('yaw_not_reached', 0, .8, 2, 'expand', False),
        ):
            with self.subTest(status=status, commands=commands, distance=distance, actions=actions, purpose=purpose):
                policy = InvestigationPolicy(None, self.ref, self.root, limits)
                policy.step = 0
                decision = ObservationDecision('move', 'investigation', xyz=[0., 6., -5.], actions=actions,
                                               purpose=purpose, arrival_yaw_deg=-90.)
                result = dict(status=status, control_commands=commands, travel_m=6.,
                              position_ned_m=[0., distance, -5.])
                with patch('lightning_vln.core.image_goal.stage1.flight', return_value=result):
                    policy.execute(self.world, obs, decision, limits, None, None)
                self.assertEqual(policy.pending is not None, pending)
                self.assertEqual(policy.executions[-1]['status'], status)

    def test_last_round_partial_move_cannot_reserve_another_round(self):
        def last_move(state):
            self.assertTrue(all(row['actions'] == 1 for row in state['options'].values()))
            return pick('expand')(state)

        result = dict(status='blocked', control_commands=4, travel_m=.8, position_ned_m=[0., .8, -5.])
        with patch('lightning_vln.core.image_goal.stage1.flight', return_value=result):
            summary = self.play([report(), last_move], 1)
        self.assertFalse(summary['arrival_turn_pending'])
        self.assertEqual(summary['status'], 'decision_limit')

    def test_stale_choice_rejected_with_no_extra_request(self):
        self.play([report(), ALIGN], 1)
        self.assertEqual(len(self.calls), 2)
        row, = logs(self.root / 'decisions.jsonl')
        self.assertIsNone(row['decision'])
        self.assertEqual(row['execution']['status'], 'invalid_decision_or_depth')
        self.assertNotIn('ALIGN(front)', self.calls[1][0]['options'])

    def test_same_framing_criterion_for_nomination_confirmation_and_blind_review(self):
        summary = self.play([report(camera=None, align='front'), pick('scan')], 1)
        self.assertIn('ALIGN(front)', self.calls[1][0]['options'])
        self.assertIsNone(summary['alignment'])  # 复核可以拒绝本轮提名
        self.assertEqual(len(self.prompts), 2)
        for prompt in [*self.prompts, PAGE]:
            for term in ('单路实拍', '整体构图', '观察方位', '相对尺度', '透视关系', '遮挡顺序', '无需恢复原始拍摄坐标'):
                self.assertIn(term, prompt)
            self.assertNotIn('复现原机位', prompt)
        self.assertEqual(summary['image_goal_version'], 'stage1_investigation_v2')
        for entry in logs(self.root / 'model.jsonl'):
            self.assertEqual(entry['prompt_version'], summary['image_goal_version'])

    def test_empty_search_and_revisit(self):
        def straight(state):
            key = next(k for k, v in state['options'].items() if v.get('flight_yaw_deg') == 0.)
            return dict(choice=key, expected='扩大视野', reason='前方')
        self.play([report(camera=None, remember='right'), straight,
                   report('continue', camera=None), pick('revisit')], 2)
        self.assertEqual(set(self.calls[1][0]['tasks']), {'search'})
        self.assertEqual(self.calls[3][0]['tasks']['history']['source'], dict(iteration=0, camera='right'))
        turn = next(o for o in self.calls[3][0]['options'].values() if o['purpose'] == 'revisit')
        self.assertIsNone(turn['mark'])
        self.assertEqual(abs(turn['arrival_yaw_deg']), 180.)

    def test_offline_frames_are_independent(self):
        (self.root/'reference.jpg').write_bytes(self.ref)
        self.play([report(), pick('reorient'), report('continue'), pick('scan')], 2)
        self.calls.clear()
        parent = TemporaryDirectory()
        self.addCleanup(parent.cleanup)
        output = Path(parent.name) / 'replay'
        with patch.object(VLM, '_http_json', side_effect=self.http(report(), pick('scan'), report(), pick('scan'))):
            replay(self.root, output, steps=[0, 1], run=True, model='test',
                   base_url='http://localhost/v1', investigation=True)
        for state, _ in self.calls[::2]:
            self.assertIsNone(state['active'])
            self.assertEqual(state['execution'], [])
        self.assertEqual([row['executed'] for row in logs(output/'results.jsonl')], [False, False])

    def test_full_mapping_only_after_live_alignment_followed_by_stop(self):
        world = StationaryWorld()
        core.save(self.root/'tasks.json', [dict(episode_id='private-episode', goal_image='ref.jpg',
                   map_name='Barnyard_test', pose=[3., 0., -2.], start_pose=dict(start_position=[0., 0., -2.],
                                                           start_quaternionr=[0, 0, 0, 1]))])
        (self.root/'ref.jpg').write_bytes(self.ref)
        for variant in ('stage1', 'full'):
            cfg = core.read(core.REPO / f'configs/experiments/image-{variant}-investigation.example.json')
            core.save(self.root/'config.json', dict(cfg, decisions=4))
            config = launcher.configure(self.root/'config.json')
            self.assertEqual(config['stage1_search'], 'investigation')
        binding = []

        def identify(state):
            target = next(r['id'] for r in state['regions'] if r.get('status') != 'live_only'
                          and r.get('depth_m', 100) < 4.)
            binding.append(target)
            return dict(action='bind', id=target, appearance='supported', ownership='supported',
                        conflict='', label='region', description='visible', reason='position')

        def stop(state):
            return dict(action='stop', waypoint_id='', id=binding[-1], reason='close')

        output = self.root / 'results'
        plan = [report(camera=None), pick('scan'), report('resolved', align='front'), ALIGN,
                identify, stop, identify, stop]
        with (patch.object(image_goal, 'AirSimWorld', return_value=world),
              patch.object(VLM, '_http_json', side_effect=self.http(*plan))):
            image_goal.run(config, output)
        episode = output/'episode_0000'
        steps = logs(episode/'decisions.jsonl')
        self.assertEqual([r['execution']['status'] for r in steps],
                         ['scan_turned', 'view_aligned', 'stop_proposed', 'stop'])
        events = logs(episode/'tools.jsonl')
        start, = [e for e in events if e['event'] == 'mapping_started']
        self.assertEqual((start['iteration'], start['replayed_frames']), (1, 0))
        self.assertEqual([e['iteration'] for e in events if e['event'] == 'calibration'], [2, 3])
        self.assertEqual(core.read(episode/'summary.json')['mapped_frames'], 3)
