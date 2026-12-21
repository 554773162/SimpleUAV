"""将本轮可用的动作编译成 Chat Completions 函数，禁止模型指定任意代码或函数。"""
import json

# 只暴露动作真正消耗的参数。每个决策动作都要求给出简短的可见依据。
_MOVE = ("waypoint_id",)
_EVIDENCE = ("id", "appearance", "ownership", "label", "description")
_SPECS = {
    "investigate": {
        "compare_views": ("核对实际变化，更新观察问题和本轮可见线索。",
                          ("comparison", "actual_change", "observed_camera", "update",
                           "question", "leads", "remember", "aligned_camera")),
    },
    "select_observation": {
        "select_goal": ("选择一项可执行取景计划或确认当前单路对齐。", ("choice", "expected")),
    },
    "stage1": {
        "choose_view": ("仅选择本轮提供的一个观察、转向、移动或对齐选项。", ("choice",)),
    },
    "layout": {
        "report_layout": ("逐项报告空间对应和取景尺度，不选择动作。",
                          ("ref_elements", "observed_element_camera_map", "relative_azimuth_and_scale",
                           "layout_comparison", "view", "prefer_current")),
    },
    "scene": {
        "scan": ("原地转向尝试恢复同框或查看后方，下一轮获取新实拍。", ()),
        "explore": ("尚未共视，选择开阔方向寻找参照。", _MOVE),
        "match_view": ("围绕已确认的参照调整方位或取景范围。", _MOVE),
        "align": ("确认同一实拍中的完整布局与遮挡顺序。", ()),
    },
    "identify": {
        "bind": ("将参考图主体暂时绑定到可见 ID，未确认的条件为 unknown。", _EVIDENCE),
        "unresolved": ("目前无法定位主体，不绑定任何 ID。", ()),
        "defer": ("保留指定 ID 的证据，暂缓判断。", _EVIDENCE),
        "reject": ("以可直接观察到的明确冲突排除指定 ID。", _EVIDENCE + ("conflict",)),
    },
    "navigate": {
        "explore": ("未绑定目标时选择可见标记继续探索。", _MOVE),
        "query_map": ("读取在线三维地图的实例、范围和关系。", ()),
        "map_changes": ("获取近期融合事件和现存 ID，核对分裂及新增实体。", ()),
        "inspect_evidence": ("查询 ID 的当前观测与历史证据。", ("id",)),
        "localize": ("获取实例相对位置、三维距离及覆盖角。", ("id",)),
        "describe": ("只用实拍裁剪补充实例描述，不改变绑定。", ("id",)),
        "recalibrate": ("用当前地图和照片重判区域归属。", ()),
        "plan_observation": ("查询指定实例周围的可见换视角标记，不飞行。", ("id",)),
        "observe": ("从当前图中选择一个标记换视角。", ("waypoint_id",)),
        "approach": ("向当前绑定的三维实例进近。", _MOVE),
        "defer": ("暂缓当前绑定，撤销拟停位。", ()),
        "stop": ("按本轮停止阶段在当前位置请求停止。", ()),
    },
    "describe": {
        "report_description": ("报告实拍区域的可见特征。", ("label", "description")),
    },
}


def function_specs(phase, fields, marks):
    """只发布当前阶段的白名单和动态 ID 集合。函数声明与 JSON 模式复用字段约束。"""
    names = fields["action"]["enum"] if "action" in fields else list(_SPECS[phase])
    specs = []
    for name in names:
        description, keys = _SPECS[phase][name]
        if "reason" in fields:
            keys += ("reason",)
        properties = {key: fields[key] for key in keys}
        if "id" in properties:
            properties["id"] = {"type": "integer", "enum": [i for i in fields["id"]["enum"] if i]}
        if name in marks:
            properties["waypoint_id"] = {"type": "string", "enum": marks[name]}
        if phase == "identify" and name in ("bind", "defer"):
            properties.update({key: {"type": "string", "enum": ["supported", "unknown"]}
                               for key in ("appearance", "ownership")})
        parameters = dict(type="object", properties=properties, required=list(keys),
                          additionalProperties=False)
        specs.append(dict(type="function", function=dict(name=name, description=description,
                                                         strict=True, parameters=parameters)))
    return specs


def decode(call, phase, functions, data, unique_pairs):
    """接受当前白名单内的一个调用。填充不参与该动作的字段后再走统一参数检查。"""
    fn = call["function"]
    name = fn.get("name")
    spec = next((f["function"] for f in functions if f["function"]["name"] == name), None)
    if spec is None or not isinstance(fn.get("arguments"), str):
        raise ValueError("函数未开放或缺少 JSON 参数")
    args = json.loads(fn["arguments"], object_pairs_hook=unique_pairs)
    if not isinstance(args, dict) or set(args) != set(spec["parameters"]["required"]):
        raise ValueError("函数参数与本轮声明不一致")
    if phase in ("describe", "layout", "stage1", "investigate", "select_observation"):
        return args
    if phase == "identify":
        defaults = dict(id=0, appearance="unknown", ownership="unknown", conflict="",
                        label="", description="")
    else:
        defaults = dict(waypoint_id="") if phase == "scene" else dict(id=0, waypoint_id="")
    return {"action": name, **defaults, **args}
