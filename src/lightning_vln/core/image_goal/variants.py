"""主实验与单项消融。配置只接受已定义的组合，避免实验标签与执行路径不一致。"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Method:
    viewpoint: bool = True
    mapping: bool = True
    late_mapping: bool = False
    calibration: bool = True
    dynamic_binding: bool = True
    active_observation: bool = True
    provisional_stop: bool = True

    def transports(self, mode):
        """各阶段实际传输协议。SimpleUAV 原生框选接口固定使用结构化 JSON。"""
        result = {"navigation": mode if self.mapping else "json_schema"}
        if self.viewpoint:
            result["scene"] = mode
        return result


_FULL = Method()
_MAPPING = Method(viewpoint=False, active_observation=False, provisional_stop=False)
_BASELINE = replace(_MAPPING, mapping=False, calibration=False, dynamic_binding=False)

# 独立取景协议不参加以 STOP 和 5 米距离计分的 VARIANTS 对照组。
STAGE1 = "stage1"
VARIANTS = {
    "baseline": _BASELINE,
    "viewpoint_only": replace(_BASELINE, viewpoint=True),
    "mapping_only": replace(_MAPPING, calibration=False),
    "mapping_calibration": _MAPPING,
    "full": _FULL,
    "no_viewpoint": replace(_FULL, viewpoint=False),
    "late_mapping": replace(_FULL, late_mapping=True),
    "no_calibration": replace(_FULL, calibration=False),
    "fixed_binding": replace(_FULL, dynamic_binding=False),
    "no_active_observation": replace(_FULL, active_observation=False),
    "direct_stop": replace(_FULL, provisional_stop=False),
}


def method(variant):
    if not isinstance(variant, str) or variant not in VARIANTS:
        raise ValueError("variant 必须为 " + ", ".join(VARIANTS))
    return VARIANTS[variant]


def transports(variant, mode):
    if variant == STAGE1:
        return {STAGE1: mode}
    return method(variant).transports(mode)
