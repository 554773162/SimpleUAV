"""Image-Goal protocol tests with intercepted model requests."""
from io import BytesIO
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from lightning_vln.core.sopan.reference import IMAGE_TARGET, ImageQwen
from lightning_vln.core.sopan.types import Source
from lightning_vln.core.types import Observation
from test_sopan_vlm import TARGET, decode, picture, selection, view


def request_data():
    packet, result = selection()
    packet["public_target"] = dict(IMAGE_TARGET)
    packet["situation_brief"] = {"capture": 2}
    for option, (capture, camera) in zip(packet["observation_options"],
                                         ((0, "left"), (2, "front"), (0, "left")), strict=True):
        key = option["option_id"]
        source = dict(capture=capture, camera=camera)
        ref = "fact-" + key
        packet["facts"].append(dict(fact_id=ref, source=source, support_ref=key))
        option.update(supporting_fact_refs=[ref], source=source, support_ref=key)
    return packet, result


class ImageQwenProtocol(unittest.TestCase):
    def setUp(self):
        buffer = BytesIO()
        exif = Image.Exif()
        exif[270] = "SECRET"
        Image.new("RGB", (22, 13), "red").save(buffer, "PNG", exif=exif)
        self.model = ImageQwen("http://localhost/v1", "", buffer.getvalue())
        self.obs = Observation(np.zeros(3), dict(front=view()))
        self.model.bind_frames({0: dict(left=view("green"), right=view("yellow")),
                                1: dict(front=view("white")), 2: self.obs.views})
        self.requests, self.responses = [], []
        mock = patch("lightning_vln.core.sopan.vlm.request_json", self.respond)
        mock.start()
        self.addCleanup(mock.stop)

    def respond(self, request, timeout):
        body = json.loads(request.data)
        self.assertNotIn("public_target", str(body))
        self.assertNotIn("detector_phrases", str(body))
        self.requests.append(body)
        return dict(choices=[dict(message=dict(content=json.dumps(self.responses.pop(0))))])

    def images(self, index=0):
        content = self.requests[index]["messages"][1]["content"]
        return [decode(item) for item in content if item["type"] == "image_url"]

    def test_no_reference_metadata_or_language_target(self):
        self.responses.append(dict(status="located", uncertainty="", objects=[
            dict(bbox_format="xyxy_0_999", bbox=[0, 0, 999, 999], visible_evidence="edges")]))
        boxes = self.model.propose(IMAGE_TARGET, self.obs)
        self.assertEqual(boxes[0]["bbox_xyxy"], [0, 0, 40, 24])
        reference, current = self.images()
        self.assertEqual(reference.size, (22, 13))
        self.assertEqual(reference.getpixel((0, 0)), (255, 0, 0))
        self.assertFalse(reference.getexif())
        self.assertEqual(current.size, (40, 24))

    def test_reference_repeated_on_verification_correction(self):
        self.responses.extend([{}, dict(candidates=[dict(id="c0", decision="uncertain",
                               visible_matches=[], visible_conflicts=[], unobserved_attributes=[])])])
        result = self.model.verify(IMAGE_TARGET, self.obs, [
            dict(id="actual", camera_id="front", bbox_xyxy=[1, 2, 11, 12])])
        self.assertEqual(result[0]["id"], "actual")
        for index in range(2):
            self.assertEqual([im.size for im in self.images(index)], [(22, 13), (40, 24), (10, 10)])

    def test_selector_only_attaches_exact_sources_with_shared_view_once(self):
        packet, response = request_data()
        self.responses.append(response)
        self.assertEqual(self.model.select(packet), response)
        self.assertEqual(packet["public_target"], IMAGE_TARGET)
        self.assertEqual([image.getpixel((0, 0)) for image in self.images()],
                         [(255, 0, 0), (0, 128, 0), (0, 0, 255)])
        body = self.requests[0]
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        labels = [item["text"] for item in body["messages"][1]["content"][1:] if item["type"] == "text"]
        self.assertIn("a / fact-a, c / fact-c", labels[1])
        self.assertIn("b / fact-b", labels[2])
        self.responses.append(dict(response, option_id="stale"))
        with self.assertRaises(ValueError):
            self.model.select(packet)

    def test_rejects_language_goals_mismatched_sources_and_missing_images_before_request(self):
        for target in (TARGET, dict(IMAGE_TARGET, gt="SECRET")):
            with self.assertRaises(ValueError):
                self.model.propose(target, self.obs)
            with self.assertRaises(ValueError):
                self.model.verify(target, self.obs, [])
            with self.assertRaises(ValueError):
                self.model.select(dict(request_data()[0], public_target=target))
        packet, _ = request_data()
        packet["facts"][0]["source"] = dict(capture=1, camera="front")
        with self.assertRaises(ValueError):
            self.model.select(packet)
        self.model.bind_frames({})
        with self.assertRaises(ValueError):
            self.model.select(request_data()[0])
        self.assertFalse(self.requests)

    def test_no_reference_for_environment_or_height(self):
        self.responses.extend([
            dict(views=[dict(view_id="2:front", summary="wall", scene_cues=[])]),
            dict(schema="search_support_surface_interpretation_v1", surface_class="unknown",
                 support_region_matches=False, confidence=.1, rationale="ambiguous")])
        source = Source(2, "front", (0, 0, 0), 0, (2, 1), (20, 12), 90, 10)
        self.model.describe([(source, self.obs.views["front"], "support")])
        self.model.terrain(dict(camera_id="down", image_shape_hw=[24, 40], component_binding={},
                                support_bbox_rgb_xyxy=[0, 0, 10, 10], actual_inlier_pixels_xy=[[5, 4]],
                                plane={}), picture())
        self.assertEqual([im.size for im in self.images(0)], [(40, 24), (40, 56)])
        self.assertEqual([im.size for im in self.images(1)], [(40, 24)])
