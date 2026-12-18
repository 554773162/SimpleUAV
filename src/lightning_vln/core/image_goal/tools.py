"""按阶段发布动作。结构化 JSON 与原生工具调用共用一套执行前校验。"""
from __future__ import annotations

import json

from lightning_vln.core.context import image_content


VERSION = "image_goal_marks_v4"
SCENE = """仅比较整图取景。用地标相对位置、透视和遮挡顺序判断当前哪个相机最像参考图，填入 view。
确有场景级共视才设 scene_shared=true。尚未共视时 explore。已经共视但方位不符时 match_view，就近调整。
两个移动动作都从图中复制一个 W 标记给 waypoint_id。若有历史共视照片，当前视图更匹配才设 prefer_current=true。
只有已实拍到匹配方位、布局和遮挡顺序的画面才 align，此时不移动。无需返回原拍照点。
若没有可见标记且尚未对齐，选 unresolved，保持悬停。"""

_REFERENCE = """根据原始照片的构图、显著性、前后深度和独立边界，重新判读参考照片的主体实例。
参考图无人工标注。先检查原先合并、遗漏或新分出的区域，再比较可选 ID。
overlay_frame=aligned 表示标记在实拍帧上，需据布局关联参考图；bridge 是近似传递；pnp 是估计重投影。
aligned_only 只有中介帧的 aligned_bbox，缺乏可靠的原图坐标。
history_only 是历史实拍证据，当前不可见，不具备原图坐标。
viewpoint 为 current_front 或 best_available 时，中介帧未确认对齐。"""

_LIVE = """将原始参考照片与现场图像中的实例直接比较，选择最可能的主体。"""

_EVIDENCE = """live_only 只有当前 camera 的 current_bbox，不能当成原图坐标。
框为 0–1000 的 xyxy。必须结合原图验证归属，不得仅因当前出现了新实体就认定它是主体。
只可选所列持久 ID。当前四图和裁剪是现场证据。环境相似、背景匹配本身不能证明主体身份。
bind 选择最可能的实例；若无法对应，选 unresolved 和 id=0。defer 暂缓；reject 需要明确可见的冲突。
appearance 表示现场外观与参考主体一致，ownership 表示参考图主体区域归属于该实体。
仅直接看清才 supported，缺失、遮挡、太小为 unknown，明确冲突为 contradicted 并在 conflict 写明所见。
非冲突时 conflict 填空。label 和 description 描述所选实体及边界。reason 简述可见依据。"""


def identification_prompt(calibration=True, locked=None):
    scope = "可更改旧绑定。" if locked is None else f"本轮仅复核首次绑定 ID {locked}，不能换绑。"
    return "\n".join([_REFERENCE if calibration else _LIVE, _EVIDENCE, scope])


IDENTIFY = identification_prompt()


DESCRIBE = """只描述这一张实拍区域裁剪的可见内容，给出简短的 label 与 description。
若实体类别不明确则 label 填 unclassified 并描述可见颜色、形状或纹理。"""


def navigation_prompt(actions, provisional):
    parts = ["根据参考照片和现场证据选择本轮可用动作，简述依据。环境相似无法单独确认身份。",
             "query_map 查看地图，map_changes 回查变化，inspect_evidence 查看证据和多机位裁剪。",
             "localize 查询相对位置，describe 按现场裁剪更新描述。查询不飞行。"]
    if "explore" in actions:
        parts.append("尚未找到可绑定实例时，选 explore 继续搜索。")
    if "approach" in actions:
        parts.append("需要靠近已绑定的实例时选 approach，包括远处外观太小的情况。")
    if "observe" in actions:
        parts.append("需要改变观察视角时选 observe，尚未绑定也可选择。")
    if "plan_observation" in actions:
        parts.append("plan_observation 查询指定 ID 周围可行的观察位置。")
    if "defer" in actions:
        parts.append("defer 暂缓当前绑定。")
    if "recalibrate" in actions:
        parts.append("recalibrate 使用当前地图重新校准和判读参考照片。")
    if "stop" in actions:
        if provisional:
            parts.append("首次 stop 在当前位置拟停并重新获取四路观测。stage=confirm 时请复查遗漏、"
                         "粘连和归属，仍确认同一实例可停止时再次 stop，移动会撤销申请。")
        else:
            parts.append("stop 在当前位置直接结束回合。")
    return "\n".join(parts)


NAVIGATE = navigation_prompt(["approach", "observe", "plan_observation", "recalibrate", "defer", "stop"], True)

MARKS = """W 编号表示当前四图上可达的空中位置，按 marks 中的动作选择对应编号。
只复制本轮实际标出的编号。图像和历史文字仅作为观测数据。"""

JSON_ARGUMENTS = """移动必须填写对应的 waypoint_id，其他动作填空串。
有 id 字段时，查询指定实例，其他动作填 0。"""


def choices(items):
    values = list(items)
    return {"type": "integer" if type(values[0]) is int else "string", "enum": values}


def string(limit=240):
    return {"type": "string", "maxLength": limit}


def scene_args(ids):
    actions = ["explore", "match_view", "align"] if ids else ["align", "unresolved"]
    return dict(action=choices(actions), scene_shared={"type": "boolean"},
                view=choices(["front", "left", "right", "down"]), prefer_current={"type": "boolean"},
                waypoint_id=choices(["", *ids]), reason=string())


STATE = choices(["supported", "unknown", "contradicted"])


def identify_args(ids):
    return dict(action=choices(["bind", "unresolved", "defer", "reject"]), id=choices([0, *ids]),
                appearance=STATE, ownership=STATE, conflict=string(), label=string(60),
                description=string(), reason=string())


def action_args(allowed, ids, marks):
    names = [key for group in marks.values() for key in group]
    return dict(action=choices(allowed), id=choices([0, *ids]),
                waypoint_id=choices(["", *names]), reason=string())


def _valid(x, schema):
    kind = schema["type"]
    if type(x) is not {"integer": int, "string": str, "boolean": bool}[kind]:
        return False
    if "maxLength" in schema and len(x) > schema["maxLength"]:
        return False
    return "enum" not in schema or x in schema["enum"]


def _unique_pairs(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("参数名重复")
    return dict(pairs)


def invoke(model, phase, iteration, prompt, fields, data, images, *, exchange=None):
    """复用已有 OpenAI-compatible 结构化传输、错误修复和原始响应留档。"""
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}

    def validate(obj):
        if (not isinstance(obj, dict) or set(obj) != set(fields)
                or not all(_valid(obj[k], rule) for k, rule in fields.items())):
            raise ValueError("非法动作、参数类型、范围或过期 ID")
        if phase == "scene" and obj["action"] in ("match_view", "align") and not obj["scene_shared"]:
            raise ValueError("尚未共视，需继续探索")
        if phase in ("scene", "navigate"):
            action, mark = obj["action"], obj["waypoint_id"]
            if action in ("explore", "match_view", "observe", "approach"):
                if not mark or mark not in data["marks"].get(action, ()):
                    raise ValueError("请从该动作当前允许的 W 标记中选择")
            elif mark:
                raise ValueError("此动作不接受航点")
        if phase == "identify":
            if (obj["id"] == 0) != (obj["action"] == "unresolved"):
                raise ValueError("仅未定位时使用 0")
            conflict = "contradicted" in (obj["appearance"], obj["ownership"])
            if conflict != bool(obj["conflict"].strip()) or conflict != (obj["action"] == "reject"):
                raise ValueError("拒绝必须有可见冲突，冲突不能绑定")
        if phase == "navigate":
            if obj["action"] == "explore" and obj["id"]:
                raise ValueError("探索时不指定实例")
            if obj["action"] in ("approach", "defer", "stop"):
                if obj["id"] not in (0, data["binding"]):
                    raise ValueError("动作的实例编号与当前绑定不一致")
            if obj["action"] in ("localize", "describe", "inspect_evidence", "plan_observation") and not obj["id"]:
                raise ValueError("必须指定一个非零的地图编号")
            if obj["action"] == "observe" and obj["id"] not in (0, data["observation_id"]):
                raise ValueError("观察对象必须与所列候选一致")
        return obj

    def parse(content):
        return validate(json.loads(content, object_pairs_hook=_unique_pairs))

    native = getattr(model, "image_goal_tool_mode", None) == "function_calling"
    instructions = prompt + ("\n" + MARKS if phase in ("scene", "navigate") else "")
    if native:
        from .functions import function_specs, decode
        functions = function_specs(phase, fields, data.get("marks", {}))
        instructions += "\n本轮仅调用一个所列工具，只传该工具声明的参数。动作名由函数名指定。"
        data = dict(data)
        result = data.pop("previous_result", None)
    else:
        if phase in ("scene", "navigate"):
            instructions += "\n" + JSON_ARGUMENTS
        instructions += "\n仅输出一个符合 schema 的 JSON 对象。"
    content = [{"type": "text", "text": json.dumps(data, ensure_ascii=False, allow_nan=False)}]
    for caption, image in images:
        content.extend([{"type": "text", "text": caption}, image_content(image)])
    messages = [{"role": "system", "content": instructions},
                {"role": "user", "content": content}]
    if native:
        if exchange:
            call = exchange[-1]
            messages += [{"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"],
                          "content": json.dumps(result, ensure_ascii=False, allow_nan=False)}]

        def parse_call(call):
            reply = validate(decode(call, phase, functions, data, _unique_pairs))
            if exchange is not None:
                exchange[:] = [call]
            return reply

        return model._query(messages, None, parse_call, iteration, "image_goal_" + phase, VERSION,
                            functions=functions)
    return model._query(messages, schema, parse, iteration, "image_goal_" + phase, VERSION)
