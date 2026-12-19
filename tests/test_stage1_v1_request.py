"""检验 V1 初始取景的实际请求与返回约束，不启动模型或仿真。"""
import hashlib
import json
import unittest

from lightning_vln.core.image_goal import v1_request


class Recorder:
    def __init__(self, mode):
        self.image_goal_tool_mode = mode

    def _query(self, messages, schema, parser, step, phase, version, *, functions=None):
        self.payload = [messages, schema, step, phase, version, functions]
        self.state = json.loads(messages[1]["content"][0]["text"])
        self.prompt = messages[0]["content"]
        self.parse = parser
        return self

    def answer(self, action, **args):
        if self.image_goal_tool_mode == "function_calling":
            return self.parse({"function": dict(name=action, arguments=json.dumps(args))})
        return self.parse(json.dumps(dict(action=action, **args)))


class V1RequestTests(unittest.TestCase):
    def setUp(self):
        self.images = [("原始参考照片", b"ref")] + [
            ("当前相机 " + n, n.encode()) for n in ("front", "left", "right", "down")]
        self.recent = [dict(action="explore", reason="比较上轮照片", status="reached")]
        self.args = dict(scene_shared=False, view="front", prefer_current=False, waypoint_id="W9", reason="继续")

    def request(self, mode, variant="v1", ids=("W3", "W9")):
        return v1_request.ask(Recorder(mode), 7, self.images, ids, self.recent, "reached", None,
                              ablation=variant)

    def test_v1_requests_match_original_with_and_without_marks(self):
        # 用 007ae176 的 tools.invoke + scene_args 和上面相同的输入生成。保留属性顺序及提示词。
        originals = {
            ("function_calling", True): "d64dd73f37a80762bedb8c9a8007caf6c0b925a162ac119ea029fd6b7fb559cb",
            ("function_calling", False): "f51194ab26f921618df012068342b5bc446da8e2cfd567820bf9fa46f52e7324",
            ("json_schema", True): "1d79623e34af08066cb8e313fb210302b185878626049ac17fa123c195ab8a90",
            ("json_schema", False): "6e1c77787291b185bdd3a5c222ff636a99a69979316bb3a8a280e46ac5714098",
        }
        for (mode, visible), expected in originals.items():
            with self.subTest(mode=mode, visible=visible):
                model = self.request(mode, ids=["W3", "W9"] if visible else [])
                raw = json.dumps(model.payload, ensure_ascii=False).encode()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), expected)

    def test_moves_and_alignment_constraints(self):
        for mode in ("json_schema", "function_calling"):
            with self.subTest(mode=mode):
                model = self.request(mode)
                self.assertEqual(model.answer("explore", **self.args), dict(action="explore", **self.args))
                with self.assertRaises(ValueError):
                    model.answer("match_view", **self.args)
                with self.assertRaises(ValueError):
                    model.answer("explore", **dict(self.args, waypoint_id="W88"))
                with self.assertRaises(ValueError):
                    model.answer("explore", **dict(self.args, waypoint_id=""))
                align = dict(scene_shared=True, view="right", reason="一致")
                if mode == "json_schema":
                    align.update(waypoint_id="", prefer_current=True)
                self.assertEqual(model.answer("align", **align), dict(
                    action="align", scene_shared=True, view="right", reason="一致", waypoint_id="", prefer_current=True))
                for extra in (dict(scene_shared=False), dict(waypoint_id="W3")):
                    with self.assertRaises(ValueError):
                        model.answer("align", **(align | extra))
                model = self.request(mode, ids=[])
                with self.assertRaises(ValueError):
                    model.answer("explore", **self.args)

    def test_ablate_only_requested_fields(self):
        for mode in ("json_schema", "function_calling"):
            for variant in ("no_view", "no_history_reason", "no_reason"):
                with self.subTest(mode=mode, variant=variant):
                    model = self.request(mode, variant)
                    current = dict(self.args)
                    if variant == "no_view":
                        self.assertNotIn("填入 view", model.prompt)
                        self.assertEqual(model.state["recent"], self.recent)
                        del current["view"]
                    else:
                        self.assertNotIn("reason", model.state["recent"][0])
                        self.assertIn("reason", self.recent[0])
                        if variant == "no_reason":
                            del current["reason"]
                    self.assertEqual(model.answer("explore", **current), dict(action="explore", **current))
                    with self.assertRaises(ValueError):
                        model.answer("explore", **dict(current, waypoint_id="W123"))
        with self.assertRaises(ValueError):
            self.request("json_schema", "unknown")

    def test_expanded_actions_keep_scene_fields(self):
        for mode in ("json_schema", "function_calling"):
            with self.subTest(mode=mode):
                model = self.request(mode, "expanded_actions")
                args = dict(self.args)
                del args["waypoint_id"]
                if mode == "json_schema":
                    args.update(waypoint_id="", camera="", direction="")
                self.assertEqual(model.answer("scan", **dict(args, direction="back"))["direction"], "back")
                self.assertEqual(model.answer("keep", **dict(args, camera="left"))["camera"], "left")
                self.assertEqual(model.answer("explore", **dict(args, waypoint_id="W3"))["waypoint_id"], "W3")
                for action, extra in (("scan", dict(direction="up")), ("keep", dict(camera="")),
                                      ("scan", dict(direction="right", camera="front"))):
                    with self.assertRaises(ValueError):
                        model.answer(action, **(args | extra))
