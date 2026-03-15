"""Keyword-first reason detector."""

from __future__ import annotations

from runtime_v2.reason.reason_schema import ReasonClassification


GOAL_KEYWORDS = ["为了", "我要", "准备", "打算"]
EFFICIENCY_KEYWORDS = ["方便", "顺手", "稳", "比较好"]
CORRECTION_KEYWORDS = ["重新", "调整", "刚刚不对"]
VERIFICATION_KEYWORDS = ["看看", "确认", "检查"]
PREPARATION_KEYWORDS = ["先", "先把"]


class ReasonRuleDetector:
    """Detect reason types from simple utterance keywords."""

    def detect(self, utterance_id: str, utterance: str) -> ReasonClassification:
        text = utterance.strip()
        if not text:
            return ReasonClassification(utterance_id, utterance, "none", 0.0, "rule")
        for keyword in GOAL_KEYWORDS:
            if keyword in text:
                return ReasonClassification(utterance_id, utterance, "goal", 1.0, "rule")
        for keyword in EFFICIENCY_KEYWORDS:
            if keyword in text:
                return ReasonClassification(utterance_id, utterance, "efficiency", 1.0, "rule")
        for keyword in CORRECTION_KEYWORDS:
            if keyword in text:
                return ReasonClassification(utterance_id, utterance, "correction", 1.0, "rule")
        for keyword in VERIFICATION_KEYWORDS:
            if keyword in text:
                return ReasonClassification(utterance_id, utterance, "verification", 1.0, "rule")
        for keyword in PREPARATION_KEYWORDS:
            if keyword in text:
                return ReasonClassification(utterance_id, utterance, "preparation", 1.0, "rule")
        return ReasonClassification(utterance_id, utterance, "none", 0.0, "rule")

