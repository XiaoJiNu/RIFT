#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py
@Date    : 2024/8/15
"""

from importlib import import_module


def _safe_get(module_path, class_name):
    try:
        module = import_module(module_path)
        return getattr(module, class_name)
    except Exception:
        return None


DummyPolicy = _safe_get("rift.cbv.planning.dummy_policy", "DummyPolicy")
PPO = _safe_get("rift.cbv.planning.rl.ppo", "PPO")
FREA = _safe_get("rift.cbv.planning.rl.frea", "FREA")
FPPORs = _safe_get("rift.cbv.planning.rl.frea", "FPPORs")
PLUTO = _safe_get("rift.cbv.planning.pluto.pluto", "PLUTO")
SFTPluto = _safe_get("rift.cbv.planning.fine_tuner.sft.sft_pluto", "SFTPluto")
RTRPluto = _safe_get("rift.cbv.planning.fine_tuner.sft.rtr_pluto.rtr_pluto", "RTRPluto")
RewardShapingPluto = _safe_get("rift.cbv.planning.fine_tuner.sft.rs_pluto.rs_pluto", "RewardShapingPluto")
ReinforcePluto = _safe_get("rift.cbv.planning.fine_tuner.rlft.reinforce_pluto.reinforce_pluto", "ReinforcePluto")
PPOPluto = _safe_get("rift.cbv.planning.fine_tuner.rlft.ppo_pluto.ppo_pluto", "PPOPluto")
GRPOPluto = _safe_get("rift.cbv.planning.fine_tuner.rlft.grpo_pluto.grpo_pluto", "GRPOPluto")
RIFTPluto = _safe_get("rift.cbv.planning.fine_tuner.rlft.rift_pluto.rift_pluto", "RIFTPluto")


CBV_POLICY_LIST = {
    key: value
    for key, value in {
        'standard': DummyPolicy,
        'ppo': PPO,
        'frea': FREA,
        'fppo_rs': FPPORs,
        'pluto': PLUTO,
        'sft_pluto': SFTPluto,
        'rtr_pluto': RTRPluto,
        'rs_pluto': RewardShapingPluto,
        'reinforce_pluto': ReinforcePluto,
        'ppo_pluto': PPOPluto,
        'grpo_pluto': GRPOPluto,
        'rift_pluto': RIFTPluto,
    }.items()
    if value is not None
}
