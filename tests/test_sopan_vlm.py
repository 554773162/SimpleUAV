"""Offline protocol tests. No model or simulated motion."""
import base64
import copy
from io import BytesIO
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lightning_vln.core.sopan.types import Source
from lightning_vln.core.sopan.vlm import Qwen, PROMPTS
from lightning_vln.core.types import Observation, View


TARGET = dict(name="chair", size="small", description="blue chair")


def picture(width=40, height=24, color="blue"):
    data = BytesIO()
    Image.new("RGB", (width, height), color).save(data, "PNG")
    return data.getvalue()


def view(color="blue"):
    return View(picture(color=color), np.ones((12, 20)), np.zeros(3), np.array([0., 0., 0., 1.]), 90., 0)


def decode(part):
    payload = part["image_url"]["url"]
    assert payload.startswith("data:image/png;base64,")
    return Image.open(BytesIO(base64.b64decode(payload.split(",")[1])))


def selection():
    contracts, assessments = [], []
    for key in ("a", "b", "c"):
        info = dict(option_id=key, local_feedback_refs=["local-" + key],
                    context_feedback_refs=["ctx-" + key], sightline_interpretation="not_recorded")
        contracts.append(dict(**info, supporting_fact_refs=["fact-" + key]))
        assessments.append(dict(**info, identity_interpretation="unverified"))
    packet = dict(facts=[], situation_brief={}, working_memory={}, observation_feedback=[],
                  region_search_feedback=[], task_cost_table={}, public_target=TARGET,
                  observation_options=[dict(option_id=k, kind="search_environment_region" if k == "a"
                                            else "inspect_target_support") for k in ("a", "b", "c")],
                  support_relations=dict(assessment_contracts=contracts))
    result = dict(option_id="b", compared_option_ids=["a", "b"], supporting_fact_refs=["fact-a"],
                  unresolved_questions=[], expected_discrimination="other side", rationale="view change",
                  option_assessments=assessments[:2])
    return packet, result


class QwenProtocol(unittest.TestCase):
    def setUp(self):
        self.model = Qwen("http://localhost:8080/v1")
        self.obs = Observation(np.zeros(3), dict(left=view("green"), front=view()))
        self.requests, self.responses = [], []
        mock = patch("lightning_vln.core.sopan.vlm.request_json", self.respond)
        mock.start()
        self.addCleanup(mock.stop)

    def respond(self, request, timeout):
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:8080/v1/chat/completions")
        self.assertEqual((body["model"], body["temperature"], body["stream"]), ("qwen3.8-flash", 0, False))
        self.requests.append((body, timeout, body["messages"][1]["content"]))
        reply = self.responses.pop(0)
        return {"choices": [{"message": {"content": reply if isinstance(reply, str) else json.dumps(reply)}}]}

    def test_selection_is_text_only_strict_and_can_abstain(self):
        packet, reply = selection()
        self.responses.extend([reply, dict(reply, option_id=None)])
        self.assertEqual(self.model.select(packet), reply)
        self.assertIsNone(self.model.select(packet)["option_id"])
        body, timeout, message = self.requests[0]
        self.assertEqual(json.loads(message), packet)
        self.assertEqual((body["max_tokens"], timeout, body["seed"]), (3072, 600, 42))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["response_format"]["json_schema"]["schema"]["properties"]["option_id"]["enum"],
                         ["a", "b", "c", None])

    def test_selector_compares_both_task_types_when_offered(self):
        packet, reply = selection()
        packet["observation_options"][0]["kind"] = "inspect_target_support"
        packet["observation_options"][2]["kind"] = "search_environment_region"
        self.responses.append(reply)
        with self.assertRaisesRegex(ValueError, "comparison"):
            self.model.select(packet)

    def test_stale_or_cross_support_output_cannot_select(self):
        packet, reply = selection()
        invalid = [dict(reply, option_id="old"), dict(reply, option_id="c"),
                   dict(reply, action="STOP"), dict(reply, supporting_fact_refs=["fact-c"]),
                   dict(reply, compared_option_ids=["b"]), dict(reply, rationale="x"*2401),
                   '{"option_id":"a","option_id":"b"}']
        for field, value in (("local_feedback_refs", ["local-b"]), ("context_feedback_refs", ["local-a"]),
                             ("sightline_interpretation", "known_blocked"), ("identity_interpretation", "confirmed")):
            altered = copy.deepcopy(reply)
            altered["option_assessments"][0][field] = value
            invalid.append(altered)
        for item in invalid:
            self.responses.append(item)
            with self.assertRaises(ValueError):
                self.model.select(packet)
        self.assertEqual(len(self.requests), len(invalid))
        with self.assertRaises(ValueError):
            self.model.select(dict(packet, facts="x"*600_000))
        self.assertEqual(len(self.requests), len(invalid))

    def test_propose_one_capture_per_camera_continuous_coordinates(self):
        box = dict(bbox_format="xyxy_0_999", bbox=[500, 0, 999, 999], visible_evidence="blue edge")
        self.responses.extend([dict(status="located", objects=[box], uncertainty=""),
                               dict(status="uncertain", objects=[box], uncertainty="occluded")])
        result = self.model.propose(dict(TARGET, hidden="SECRET"), self.obs)
        self.assertEqual(result, [dict(id="front:0", camera_id="front", bbox_xyxy=[500*40/999, 0., 40., 24.])])
        for body, timeout, message in self.requests:
            self.assertEqual((len(message), timeout, body["max_tokens"]), (2, 120, 1536))
            self.assertNotIn("seed", body)
            self.assertNotIn("SECRET", message[0]["text"])
            self.assertFalse(body["enable_thinking"])
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(decode(message[1]).size, (40, 24))

    def test_verify_no_history_one_correction_same_rgb_and_crops(self):
        candidates = [dict(id="internal-7", camera_id="left", bbox_xyxy=[1.4, 2.8, 11.3, 14.6],
                           expectation="SECRET")]
        verdict = dict(id="c0", decision="accept", visible_matches=["blue"],
                       visible_conflicts=[], unobserved_attributes=[])
        self.responses.extend([dict(candidates=[dict(verdict, visible_matches=[])]), dict(candidates=[verdict])])
        self.assertEqual(self.model.verify(TARGET, self.obs, []), [])
        self.assertEqual(self.model.verify(TARGET, self.obs, candidates), [dict(verdict, id="internal-7")])
        body, timeout, first = self.requests[0]
        self.assertEqual((timeout, body["max_tokens"]), (180, 768))
        self.assertNotIn("response_format", body)
        self.assertNotIn("internal-7", first[0]["text"])
        self.assertNotIn("SECRET", first[0]["text"])
        self.assertEqual(decode(first[2]).getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(decode(first[4]).getpixel((0, 0)), (0, 128, 0))
        self.assertEqual(decode(first[6]).size, (11, 13))
        self.assertEqual(first, self.requests[1][2][:-1])
        with self.assertRaises(ValueError):
            self.model.verify(TARGET, self.obs, [dict(candidates[0], bbox_xyxy=[0, 0, 41, 25])])
        self.responses.extend(["bad json", '{"candidates":[]}'])
        with self.assertRaises(ValueError):
            self.model.verify(TARGET, self.obs, candidates)
        self.assertEqual(len(self.requests), 4)

    def test_describe_cannot_attach_unrelated_content_to_support(self):
        source = Source(3, "front", (0, 0, 0), 0, (2, 1), (20, 12), 90, 10)
        cue = dict(label="wall", kind="structure", scope="support_local", support_refs=["voxel"],
                   box_normalized_xyxy=[0, 0, .1, 1], uncertainties=[], occlusion="unknown")
        row = dict(view_id="3:front", summary="wall", scene_cues=[cue])
        views = [(source, self.obs.views["front"], "voxel")]
        self.responses.append(dict(views=[row]))
        self.assertEqual(self.model.describe(views), [row])
        body, timeout, message = self.requests[0]
        self.assertEqual((timeout, body["max_tokens"]), (180, 1800))
        packet = json.loads(message[0]["text"])
        self.assertTrue(packet["query_independent"])
        self.assertNotIn("public_target", packet)
        self.assertEqual(packet["views"][0]["supports"][0]["pixel_xy"], [5, 3])
        self.assertEqual(decode(message[4]).size, (40, 56))
        for change in (dict(support_refs=["other"]), dict(scope="unbound_object")):
            self.responses.append(dict(views=[dict(row, scene_cues=[dict(cue, **change)])]))
            with self.assertRaises(ValueError):
                self.model.describe(views)

    def test_terrain_confidence_is_finite_and_not_bool(self):
        packet = dict(camera_id="down", image_shape_hw=[24, 40], component_binding={},
                      support_bbox_rgb_xyxy=[0, 0, 10, 10], actual_inlier_pixels_xy=[[5, 4]], plane={})
        result = dict(schema="search_support_surface_interpretation_v1", surface_class="roof",
                      support_region_matches=True, confidence=.75, rationale="shingles")
        self.responses.extend([result, dict(result, confidence=True), dict(result, confidence=math.nan)])
        self.assertEqual(self.model.terrain(packet, picture()), result)
        body, timeout, _ = self.requests[0]
        self.assertEqual((body["max_tokens"], timeout, body["seed"]), (600, 180, 42))
        self.assertFalse(body["enable_thinking"])
        for _ in range(2):
            with self.assertRaises(ValueError):
                self.model.terrain(packet, picture())

    def test_prompt_override_requires_all_five_interfaces(self):
        with self.assertRaises(ValueError):
            Qwen("http://localhost/v1", prompts={"select": "only one"})
        self.assertEqual(Qwen("http://localhost/v1", prompts=PROMPTS).prompts, PROMPTS)
