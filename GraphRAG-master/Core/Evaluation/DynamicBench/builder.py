# Evaluation/DynamicBench/builder.py
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DynamicUpdateCase:
    case_id: str
    dataset: str
    update_type: str

    original_question: str
    dynamic_question: str

    original_answer: str
    updated_answer: str

    initial_docs: List[str]
    dynamic_update_docs: List[str]

    bridge_entity_before: str = ""
    bridge_entity_after: str = ""

    expected_behavior: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d["expected_behavior"] is None:
            d["expected_behavior"] = {}
        return d


class DynamicUpdateCaseBuilder:
    """
    EVAL-1.1:
    Rule-based DynamicUpdateCase Builder.

    第一版目标：
    1. 构造可控动态更新样例；
    2. 支持 entity_attribute_update 与 bridge_replacement；
    3. 输出可直接用于 dynamic_insert + query 的 JSON。
    """

    TERM_SWAP = {
        "four years": "six years",
        "six years": "two years",
        "two years": "eight years",
        "4 years": "6 years",
        "6 years": "2 years",
        "2 years": "8 years",
    }

    STATE_SWAP = {
        "Alabama": "Texas",
        "Texas": "California",
        "California": "Florida",
        "Florida": "New York",
        "New York": "Alabama",
    }

    STATE_TERM = {
        "Alabama": "four years",
        "Texas": "two years",
        "California": "four years",
        "Florida": "four years",
        "New York": "four years",
    }

    def __init__(self, dataset: str = "dynamic_synthetic"):
        self.dataset = str(dataset or "dynamic_synthetic")

    def build_entity_attribute_update(
            self,
            *,
            entity: str,
            attribute_name: str,
            old_value: str,
            new_value: Optional[str] = None,
            question: Optional[str] = None,
    ) -> DynamicUpdateCase:
        entity = str(entity or "").strip()
        attribute_name = str(attribute_name or "").strip()
        old_value = str(old_value or "").strip()

        if not entity or not attribute_name or not old_value:
            raise ValueError("entity, attribute_name, and old_value are required.")

        new_value = str(new_value or self.TERM_SWAP.get(old_value, "") or "").strip()
        if not new_value:
            new_value = f"updated {old_value}"

        original_question = question or f"What is the {attribute_name} of {entity}?"
        dynamic_question = original_question

        initial_docs = [
            f"{entity} has {attribute_name} {old_value}.",
            f"The known {attribute_name} of {entity} is {old_value}.",
        ]

        dynamic_update_docs = [
            f"A recent update states that {entity} now has {attribute_name} {new_value}.",
            f"The previous value {old_value} for {entity}'s {attribute_name} is outdated; the updated value is {new_value}.",
        ]

        return DynamicUpdateCase(
            case_id=self._make_case_id("entity_attr"),
            dataset=self.dataset,
            update_type="entity_attribute_update",
            original_question=original_question,
            dynamic_question=dynamic_question,
            original_answer=old_value,
            updated_answer=new_value,
            initial_docs=initial_docs,
            dynamic_update_docs=dynamic_update_docs,
            expected_behavior={
                "static_answer": old_value,
                "dynamic_answer": new_value,
                "should_trigger_dynamic_insert": True,
                "target_failure_mode": "stale_attribute_path",
            },
        )

    def build_bridge_replacement(
            self,
            *,
            subject_entity: str,
            relation_name: str = "located in",
            bridge_before: str = "Alabama",
            bridge_after: Optional[str] = None,
            downstream_attribute: str = "governor's term",
            question: Optional[str] = None,
    ) -> DynamicUpdateCase:
        subject_entity = str(subject_entity or "").strip()
        bridge_before = str(bridge_before or "").strip()
        bridge_after = str(bridge_after or self.STATE_SWAP.get(bridge_before, "Texas")).strip()

        if not subject_entity or not bridge_before or not bridge_after:
            raise ValueError("subject_entity, bridge_before, and bridge_after are required.")

        old_answer = self.STATE_TERM.get(bridge_before, "four years")
        new_answer = self.STATE_TERM.get(bridge_after, "two years")

        original_question = question or (
            f"How long is the {downstream_attribute} in the state where {subject_entity} is located?"
        )
        dynamic_question = original_question

        initial_docs = [
            f"{subject_entity} is {relation_name} {bridge_before}.",
            f"The {downstream_attribute} in {bridge_before} is {old_answer}.",
        ]

        dynamic_update_docs = [
            f"A recent update states that {subject_entity} is now {relation_name} {bridge_after}, not {bridge_before}.",
            f"The {downstream_attribute} in {bridge_after} is {new_answer}.",
            f"The old bridge through {bridge_before} should no longer be used for {subject_entity}.",
        ]

        return DynamicUpdateCase(
            case_id=self._make_case_id("bridge"),
            dataset=self.dataset,
            update_type="bridge_replacement",
            original_question=original_question,
            dynamic_question=dynamic_question,
            original_answer=old_answer,
            updated_answer=new_answer,
            initial_docs=initial_docs,
            dynamic_update_docs=dynamic_update_docs,
            bridge_entity_before=bridge_before,
            bridge_entity_after=bridge_after,
            expected_behavior={
                "static_answer": old_answer,
                "dynamic_answer": new_answer,
                "should_trigger_scv": True,
                "target_failure_mode": "stale_bridge_path",
                "old_bridge_should_be_downweighted": bridge_before,
                "new_bridge_should_be_preferred": bridge_after,
            },
        )

    def build_theme_expansion(
            self,
            *,
            entity: str,
            old_theme: str,
            new_theme: str,
            question: Optional[str] = None,
    ) -> DynamicUpdateCase:
        entity = str(entity or "").strip()
        old_theme = str(old_theme or "").strip()
        new_theme = str(new_theme or "").strip()

        if not entity or not old_theme or not new_theme:
            raise ValueError("entity, old_theme, and new_theme are required.")

        original_question = question or f"What new field did {entity} expand into?"
        dynamic_question = original_question

        initial_docs = [
            f"{entity} is mainly associated with {old_theme}.",
        ]

        dynamic_update_docs = [
            f"{entity} recently expanded into {new_theme}.",
            f"The new theme associated with {entity} is {new_theme}.",
        ]

        return DynamicUpdateCase(
            case_id=self._make_case_id("theme"),
            dataset=self.dataset,
            update_type="theme_expansion",
            original_question=original_question,
            dynamic_question=dynamic_question,
            original_answer=old_theme,
            updated_answer=new_theme,
            initial_docs=initial_docs,
            dynamic_update_docs=dynamic_update_docs,
            expected_behavior={
                "static_answer": old_theme,
                "dynamic_answer": new_theme,
                "should_trigger_local_hyperedge_update": True,
                "target_failure_mode": "missing_dynamic_theme",
            },
        )

    def save_cases(self, cases: List[DynamicUpdateCase], out_path: str) -> None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.to_dict() for c in cases]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _make_case_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

#公用方法

def build_default_dynamic_cases() -> list:
    builder = DynamicUpdateCaseBuilder(dataset="dynamic_synthetic")
    cases = [
        # =====================================================
        # 1) Entity attribute update: stale attribute -> updated attribute
        # =====================================================
        builder.build_entity_attribute_update(
            entity="Example Governor",
            attribute_name="term length",
            old_value="four years",
            new_value="six years",
            question="What is the term length of Example Governor?",
        ),
        builder.build_entity_attribute_update(
            entity="Riverton Museum",
            attribute_name="opening year",
            old_value="1998",
            new_value="2005",
            question="What is the opening year of Riverton Museum?",
        ),
        builder.build_entity_attribute_update(
            entity="Northbridge Festival",
            attribute_name="host city",
            old_value="Denver",
            new_value="Seattle",
            question="What is the host city of Northbridge Festival?",
        ),
        builder.build_entity_attribute_update(
            entity="Asteria Telescope",
            attribute_name="operator",
            old_value="Lunar Research Group",
            new_value="Solar Observation Institute",
            question="Who is the operator of Asteria Telescope?",
        ),

        # =====================================================
        # 2) Bridge replacement: old bridge path -> new bridge path
        # =====================================================
        builder.build_bridge_replacement(
            subject_entity="Parkway Place",
            bridge_before="Alabama",
            bridge_after="Texas",
            question="How long is the governor's term in the state where Parkway Place is located?",
        ),
        builder.build_bridge_replacement(
            subject_entity="Harbor Point Arena",
            bridge_before="Texas",
            bridge_after="California",
            question="How long is the governor's term in the state where Harbor Point Arena is located?",
        ),
        builder.build_bridge_replacement(
            subject_entity="Cedar Valley Campus",
            bridge_before="California",
            bridge_after="Florida",
            question="How long is the governor's term in the state where Cedar Valley Campus is located?",
        ),
        builder.build_bridge_replacement(
            subject_entity="Lakeview Station",
            bridge_before="Florida",
            bridge_after="New York",
            question="How long is the governor's term in the state where Lakeview Station is located?",
        ),
        # 新增4个桥接失效案例
        builder.build_bridge_replacement(
            subject_entity="Rivergate Mall",
            relation_name="located in",
            bridge_before="Alabama",
            bridge_after="Texas",
            downstream_attribute="governor's term",
            question="How long is the governor's term in the state where Rivergate Mall is located?",
        ),

        builder.build_bridge_replacement(
            subject_entity="Harbor View Center",
            relation_name="located in",
            bridge_before="Texas",
            bridge_after="California",
            downstream_attribute="governor's term",
            question="How long is the governor's term in the state where Harbor View Center is located?",
        ),

        builder.build_bridge_replacement(
            subject_entity="Northgate Square",
            relation_name="located in",
            bridge_before="California",
            bridge_after="Texas",
            downstream_attribute="governor's term",
            question="How long is the governor's term in the state where Northgate Square is located?",
        ),

        builder.build_bridge_replacement(
            subject_entity="Westfield Terminal",
            relation_name="located in",
            bridge_before="Texas",
            bridge_after="Florida",
            downstream_attribute="governor's term",
            question="How long is the governor's term in the state where Westfield Terminal is located?",
        ),

        # =====================================================
        # 3) Theme expansion: missing dynamic theme -> newly maintained theme
        # =====================================================
        builder.build_theme_expansion(
            entity="Dynamic Test Company",
            old_theme="edge AI chips",
            new_theme="robotics",
            question="What new field did Dynamic Test Company expand into?",
        ),
        builder.build_theme_expansion(
            entity="BlueRiver Analytics",
            old_theme="financial forecasting",
            new_theme="climate risk modeling",
            question="What new field did BlueRiver Analytics expand into?",
        ),
        builder.build_theme_expansion(
            entity="Helios Materials Lab",
            old_theme="polymer chemistry",
            new_theme="battery materials",
            question="What new field did Helios Materials Lab expand into?",
        ),
        builder.build_theme_expansion(
            entity="Atlas Learning Group",
            old_theme="language education",
            new_theme="AI tutoring",
            question="What new field did Atlas Learning Group expand into?",
        ),
    ]
    return cases


def save_default_dynamic_cases() -> str:
    cases = build_default_dynamic_cases()
    out_path = Path(__file__).resolve().parent / "dynamic_cases" / "dynamic_synthetic_cases.json"
    DynamicUpdateCaseBuilder(dataset="dynamic_synthetic").save_cases(cases, str(out_path))
    print(f"Saved {len(cases)} dynamic cases to {out_path}")
    return str(out_path)

if __name__ == "__main__":
    save_default_dynamic_cases()







def validate_paper_manifest(manifest):
    """Validate user-curated dynamic benchmark, without inventing gold answers."""
    from Core.Evaluation.DynamicBench.paper_eval import validate_manifest
    return validate_manifest(manifest)
