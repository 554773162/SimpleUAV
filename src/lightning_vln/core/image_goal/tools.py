"""按阶段发布动作。结构化 JSON 与原生工具调用共用一套执行前校验。"""
from __future__ import annotations

import json

from lightning_vln.core.context import image_content


VERSION = "image_goal_framing_v6"
LAYOUT = """只比较完整取景。先看原始参考照片，再核对当前前、左、右、下四幅未标记实拍。
ref_elements 列出参考图中 2 至 4 个不同空间参照，可包括前方小结构、道路、地平线或背景建筑。
按可见边界区分相互重叠的区域，分别填写 name、景深层 layer、横向位置 side 和原始参考照片中的 ref_bbox。
只框出实际可见的参照，不补全被遮部分。ref_bbox 和现场 bbox 分别按各自画面归一化为 0–1000 的 xyxy，难以框定填 []。
observed_element_camera_map 逐项复用 name。仅有当前实拍支持同一处地标时才列出 cameras，列举所有能确认的相机。
角度不同、仅见侧面或顶部也可确认地标。单纯同类或历史照片中出现不算。evidence 给出具体可见依据。
bbox 来自 cameras 首个相机。未看到或不确定时 cameras 和 bbox 均填 []。
逐项填写 scale_axis。只有两个框沿同一方向覆盖同一段完整物理边界、视角可比时才选 height 或 width，优先高度。
边界被裁切、遮挡、透视缩短明显、任一框缺失或跨度不确定时填 none。仍可报告已确认的地标对应。
比较同一参照在两图中的成像占比，不估计米数、角度或评分。
layout_comparison 比较参考图与当前画面的前后遮挡、相对方位、共同入镜范围，说明靠近或拉远将改变什么。
relative_azimuth_and_scale 选 unseen（无对应）、too_far（过远）、side_or_above（侧方或上方）、
too_close（过近，需恢复整体）、partial（局部对应）、aligned（同一实拍里布局、方位与遮挡顺序均吻合）。
view 填当前最有助于恢复构图的相机，prefer_current 表示它比此前保留的共视照片更接近参考构图。
历史只是取景变化的证据，始终重新核对原始画面。此轮不选航点。"""

SCENE = """基于本轮分区对应、实拍图和标记的预期作用，决定如何恢复参考图的整体取景。
尚无已确认参照时用 explore 寻找视野开阔的观察位置。已有参照后用 match_view，比较绕行和调节取景范围的效果。
若 scale_hint.status 为 estimated，结合 direction 和 mark_effects 比较能同时恢复取景尺度与方位的标记。
widen 表示拉远，closer 表示靠近，hold 表示维持尺度。若为 unavailable，依据可见布局和遮挡关系判断。
mark_effects 中的 projected_size 是同方位虚拟投影的大小比较，不能保证到达后实际可见。
可用 scan 时，无需移动即可重看。scan_purpose=joint_frame 表示尝试把分散参照转入前视图，rear 表示查看后方盲区。
原地转向不会增大参照距离，过近时用 match_view 拉远。scan 的 waypoint_id 留空。
若历史已共视但本轮暂时失去参照，继续用 match_view 恢复取景。以本轮 marks 为准。
fragmented 表示已对应的要素分散在不同相机。优先比较能恢复同框的拉远、侧移或抬高位置。
不要因单个结构相似就不断靠近。过远时可缩短距离，过近时考虑退出局部空间。恢复航点也只选当前可见编号。
已在同一相机确认整体方位、布局和遮挡顺序一致才能 align，无需回到原拍照点。
reason 简述该选择相对其他可行位置能保留或恢复哪些空间关系。"""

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


def layout_args():
    def objects(**props):
        return dict(type="array", minItems=2, maxItems=4,
                    items=dict(type="object", properties=props, required=list(props),
                               additionalProperties=False))

    cameras = choices(["front", "left", "right", "down"])
    box = dict(type="array", items=dict(type="integer", minimum=0, maximum=1000), maxItems=4)
    return dict(
        ref_elements=objects(name=string(60), layer=choices(["foreground", "midground", "background"]),
                             side=choices(["left", "center", "right"]), ref_bbox=box),
        observed_element_camera_map=objects(
            name=string(60), cameras=dict(type="array", items=cameras, maxItems=4),
            bbox=box, scale_axis=choices(["height", "width", "none"]),
            evidence=string(160)),
        relative_azimuth_and_scale=choices(["unseen", "too_far", "side_or_above", "too_close", "partial", "aligned"]),
        layout_comparison=string(320), view=cameras, prefer_current={"type": "boolean"})


def _validate_layout(obj):
    def check_box(box):
        if box and (len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("参考图和现场框均需非空的 xyxy 区域，无法框定时填空列表")

    refs = [r["name"] for r in obj["ref_elements"]]
    rows = obj["observed_element_camera_map"]
    if (not all(name.strip() and name == name.strip() for name in refs)
            or len(set(refs)) != len(refs) or len(rows) != len(refs)
            or set(refs) != {row["name"] for row in rows}):
        raise ValueError("参考图需要不同的空间要素，每项对应一条同名的相机记录")
    if not obj["layout_comparison"].strip():
        raise ValueError("请对照实拍说明整体空间关系")
    for item in obj["ref_elements"]:
        check_box(item["ref_bbox"])
    for row in rows:
        views, box = row["cameras"], row["bbox"]
        if len(views) != len(set(views)) or (views and not row["evidence"].strip()):
            raise ValueError("已对应的相机不可重复，必须说明当前实拍证据")
        check_box(box)
        if box and not views:
            raise ValueError("框必须来自首个对应相机，无法框定时填空列表")


def scene_args(marks, can_align, can_scan=False):
    actions = list(marks) + (["align"] if can_align else []) + (["scan"] if can_scan else [])
    ids = [key for group in marks.values() for key in group]
    return dict(action=choices(actions), waypoint_id=choices(["", *ids]), reason=string())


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
    if kind == "array":
        return (isinstance(x, list) and schema.get("minItems", 0) <= len(x) <= schema["maxItems"]
                and all(_valid(item, schema["items"]) for item in x))
    if kind == "object":
        fields = schema["properties"]
        return isinstance(x, dict) and set(x) == set(fields) and all(_valid(x[k], v) for k, v in fields.items())
    if type(x) is not {"integer": int, "string": str, "boolean": bool}[kind]:
        return False
    if kind == "integer" and not schema.get("minimum", x) <= x <= schema.get("maximum", x):
        return False
    if "maxLength" in schema and len(x) > schema["maxLength"]:
        return False
    return "enum" not in schema or x in schema["enum"]


def _unique_pairs(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("参数名重复")
    return dict(pairs)


def invoke(model, phase, iteration, prompt, fields, data, images, *, exchange=None, version=VERSION):
    """复用已有 OpenAI-compatible 结构化传输、错误修复和原始响应留档。"""
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}

    def validate(obj):
        if (not isinstance(obj, dict) or set(obj) != set(fields)
                or not all(_valid(obj[k], rule) for k, rule in fields.items())):
            raise ValueError("非法动作、参数类型、范围或过期 ID")
        if phase == "layout":
            _validate_layout(obj)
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

        return model._query(messages, None, parse_call, iteration, "image_goal_" + phase, version,
                            functions=functions)
    return model._query(messages, schema, parse, iteration, "image_goal_" + phase, version)
