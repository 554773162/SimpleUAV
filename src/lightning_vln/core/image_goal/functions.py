"""将本轮可用的动作编译成 Chat Completions 函数，禁止模型指定任意代码或函数。"""
import json

# 只暴露动作真正消耗的参数。每个决策动作都要求给出简短的可见依据。
_SCENE = ("scene_shared", "view", "azimuth_error_deg")
_MOVE = ("xyz", "yaw_deg")
_EVIDENCE = ("id", "appearance", "ownership", "label", "description")
_SPECS = {
    "scene": {
        "explore": ("探索或转向，报告是否已共视。", _SCENE + _MOVE),
        "match_view": ("场景已共视，就近调整取景方位。", _SCENE + _MOVE),
        "align": ("确认实际相机中已有匹配布局和遮挡顺序的画面。", _SCENE),
    },
    "identify": {
        "bind": ("将参考图主体暂时绑定到可见 ID，未确认的条件为 unknown。", _EVIDENCE),
        "unresolved": ("目前无法定位主体，不绑定任何 ID。", ()),
        "defer": ("保留指定 ID 的证据，暂缓判断。", _EVIDENCE),
        "reject": ("以可直接观察到的明确冲突排除指定 ID。", _EVIDENCE + ("conflict",)),
    },
    "navigate": {
        "query_map": ("读取在线三维地图的实例、范围和关系。", ()),
        "map_changes": ("获取近期融合事件和现存 ID，核对分裂及新增实体。", ()),
        "inspect_evidence": ("查询 ID 的证据缺口、几何风险和可用核验建议。", ("id",)),
        "localize": ("获取实例相对位置、三维距离及覆盖角。", ("id",)),
        "describe": ("只用实拍裁剪补充实例描述，不改变绑定。", ("id",)),
        "recalibrate": ("用当前地图和照片重判区域归属，可能改变绑定。", ()),
        "plan_observation": ("按 need 生成候选。id=0 时 xyz 为假设区域世界点，否则填当前位置。",
                             ("id", "need", "xyz")),
        "observe": ("选择当前列出的一个观察航点，不改写其坐标或朝向。", ("waypoint_id",)),
        "reposition": ("短程调整观测位置或原地转向。", _MOVE),
        "approach": ("向当前绑定的三维实例进近。", _MOVE),
        "propose_stop": ("飞抵预期可停止的悬停位，抵达后重新核验。", _MOVE),
        "defer": ("暂缓当前绑定，撤销拟停位。", ()),
        "stop": ("对已通过核验的当前绑定请求停止。", ()),
    },
    "describe": {
        "report_description": ("报告实拍区域的可见特征。", ("label", "description")),
    },
}


def function_specs(phase, fields):
    """只发布当前阶段的白名单和动态 ID 集合。函数声明与 JSON 模式复用字段约束。"""
    names = fields["action"]["enum"] if "action" in fields else ["report_description"]
    specs = []
    for name in names:
        description, keys = _SPECS[phase][name]
        if "reason" in fields:
            keys += ("reason",)
        properties = {key: fields[key] for key in keys}
        if "id" in properties and name != "plan_observation":
            properties["id"] = {"type": "integer", "enum": [i for i in fields["id"]["enum"] if i]}
        if name == "observe":
            properties["waypoint_id"] = {"type": "string", "enum": [
                w for w in fields["waypoint_id"]["enum"] if w]}
        if name in ("align", "match_view"):
            properties["scene_shared"] = {"type": "boolean", "enum": [True]}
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
    if phase == "describe":
        return args
    if phase == "identify":
        defaults = dict(id=0, appearance="unknown", ownership="unknown", conflict="",
                        label="", description="")
    else:
        defaults = dict(xyz=data["position_ned_m"], yaw_deg=0.)
        if phase == "navigate":
            defaults.update(id=0, need="verify", waypoint_id="")
    return {"action": name, **defaults, **args}
