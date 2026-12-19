"""保留 007ae176 的 scene 请求。线上用原版，单项消融只供同帧回放。"""
import json

from lightning_vln.core.context import image_content

from . import tools
from .functions import decode


VERSION = "image_goal_marks_v4"
SCENE = """仅比较整图取景。用地标相对位置、透视和遮挡顺序判断当前哪个相机最像参考图，填入 view。
确有场景级共视才设 scene_shared=true。尚未共视时 explore。已经共视但方位不符时 match_view，就近调整。
两个移动动作都从图中复制一个 W 标记给 waypoint_id。若有历史共视照片，当前视图更匹配才设 prefer_current=true。
只有已实拍到匹配方位、布局和遮挡顺序的画面才 align，此时不移动。无需返回原拍照点。
若没有可见标记且尚未对齐，选 unresolved，保持悬停。"""
ABLATIONS = ("v1", "no_view", "no_reason", "no_history_reason", "expanded_actions")
_VIEWS = ("front", "left", "right", "down")
_TURNS = ("left", "right", "back")
_DESCRIPTIONS = {
    "explore": "选择当前图中的位置探索，报告是否已共视。",
    "match_view": "场景已共视，就近调整取景方位。",
    "unresolved": "无可见航点且尚未对齐，保持悬停。",
    "align": "确认实际相机中已有匹配布局和遮挡顺序的画面。",
    "scan": "原地转向查看其他方向。",
    "keep": "保留当前一路实拍供随后比较。",
}


def _fields(ids, ablation):
    actions = ["explore", "match_view", "align"] if ids else ["align", "unresolved"]
    if ablation == "expanded_actions":
        actions.extend(("scan", "keep"))
    fields = dict(action=tools.choices(actions), scene_shared={"type": "boolean"},
                  view=tools.choices(_VIEWS), prefer_current={"type": "boolean"},
                  waypoint_id=tools.choices(["", *ids]), reason=tools.string())
    if ablation == "no_view":
        del fields["view"]
    if ablation == "no_reason":
        del fields["reason"]
    if ablation == "expanded_actions":
        fields.update(direction=tools.choices(["", *_TURNS]), camera=tools.choices(["", *_VIEWS]))
    return fields


def _schema(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def _functions(fields, marks):
    functions = []
    for name in fields["action"]["enum"]:
        props = {key: fields[key] for key in ("scene_shared", "view") if key in fields}
        if name != "align":
            props["prefer_current"] = fields["prefer_current"]
        if name in ("align", "match_view"):
            props["scene_shared"] = dict(type="boolean", enum=[True])
        if name in marks:
            props["waypoint_id"] = tools.choices(marks[name])
        if name == "scan":
            props["direction"] = tools.choices(_TURNS)
        if name == "keep":
            props["camera"] = tools.choices(_VIEWS)
        if "reason" in fields:
            props["reason"] = fields["reason"]
        functions.append(dict(type="function", function=dict(
            name=name, description=_DESCRIPTIONS[name], strict=True, parameters=_schema(props))))
    return functions


def _validate(obj, fields, marks):
    if (not isinstance(obj, dict) or set(obj) != set(fields)
            or not all(tools._valid(obj[k], rule) for k, rule in fields.items())):
        raise ValueError("非法动作、参数类型、范围或过期 ID")
    action, mark = obj["action"], obj["waypoint_id"]
    if action in ("match_view", "align") and not obj["scene_shared"]:
        raise ValueError("尚未共视，需继续探索")
    if action in marks:
        if not mark or mark not in marks[action]:
            raise ValueError("请从该动作当前允许的 W 标记中选择")
    elif mark:
        raise ValueError("此动作不接受航点")
    if bool(obj.get("direction")) != (action == "scan") or bool(obj.get("camera")) != (action == "keep"):
        raise ValueError("仅 scan 必须指定方向，仅 keep 必须指定保留的相机")
    return obj


def ask(model, step, images, ids, recent, last_status, last_error, match_steps=0, mapping=False,
        *, ablation="v1"):
    """按原顺序发送参考图、可选的历史共视照片及四路 Mark 实拍。"""
    if ablation not in ABLATIONS:
        raise ValueError(f"未知的 scene 消融条件 {ablation}")
    ids = list(ids)
    recent = list(recent)
    if ablation in ("no_reason", "no_history_reason"):
        recent = [{k: v for k, v in row.items() if k != "reason"} for row in recent]
    marks = {"explore": ids, "match_view": ids}
    data = dict(step=step, recent=recent, last_status=last_status, last_error=last_error,
                mapping=mapping, match_steps=match_steps, marks=marks)
    fields = _fields(ids, ablation)
    native = getattr(model, "image_goal_tool_mode", None) == "function_calling"
    prompt = SCENE
    if ablation == "no_view":
        prompt = prompt.replace("判断当前哪个相机最像参考图，填入 view", "比较现场画面与参考图")
    if ablation == "expanded_actions":
        prompt += "\n也可用 scan 指定 direction 原地转向，或 keep 指定 camera 保留当前实拍。"
        if not native:
            prompt += "未使用的 direction、camera 填空串。"
    prompt += "\n" + tools.MARKS
    if native:
        prompt += "\n本轮仅调用一个所列工具，只传该工具声明的参数。动作名由函数名指定。"
    else:
        prompt += "\n" + tools.JSON_ARGUMENTS + "\n仅输出一个符合 schema 的 JSON 对象。"
    content = [{"type": "text", "text": json.dumps(data, ensure_ascii=False, allow_nan=False)}]
    for caption, image in images:
        content.extend([{"type": "text", "text": caption}, image_content(image)])
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    version = VERSION if ablation == "v1" else VERSION + "_" + ablation
    if native:
        functions = _functions(fields, marks)

        def parse_call(call):
            args = decode(call, "scene", functions, data, tools._unique_pairs)
            reply = dict(action=args["action"], waypoint_id="", prefer_current=True) | args
            if ablation == "expanded_actions":
                reply.setdefault("direction", "")
                reply.setdefault("camera", "")
            return _validate(reply, fields, marks)

        return model._query(messages, None, parse_call, step, "image_goal_scene", version, functions=functions)

    def parse(text):
        return _validate(json.loads(text, object_pairs_hook=tools._unique_pairs), fields, marks)

    return model._query(messages, _schema(fields), parse, step, "image_goal_scene", version)
