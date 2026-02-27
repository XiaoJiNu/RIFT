#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py
@Date    : 2023/10/4
"""

from importlib import import_module


def _safe_get(module_path, class_name):
    try:
        module = import_module(module_path)
        return getattr(module, class_name)
    except Exception:
        return None


Behavior = _safe_get("rift.ego.behavior", "Behavior")
PPO = _safe_get("rift.ego.rl.ppo", "PPO")
ExpertDisturb = _safe_get("rift.ego.expert_disturb", "ExpertDisturb")
Expert = _safe_get("rift.ego.expert.expert", "Expert")
PlanT = _safe_get("rift.ego.plant.plant", "PlanT")
PDM_LITE = _safe_get("rift.ego.pdm_lite.pdm_lite", "PDM_LITE")
VAD = _safe_get("rift.ego.b2d.e2e_agent", "VAD")
UniAD = _safe_get("rift.ego.b2d.e2e_agent", "UniAD")
SparseDrive = _safe_get("rift.ego.b2d.e2e_agent", "SparseDrive")


EGO_POLICY_LIST = {
    key: value
    for key, value in {
        'behavior': Behavior,
        'ppo': PPO,
        'expert': Expert,
        'plant': PlanT,
        'expert_disturb': ExpertDisturb,
        'pdm_lite': PDM_LITE,
        'vad': VAD,
        'uniad': UniAD,
        'sparsedrive': SparseDrive,
    }.items()
    if value is not None
}
