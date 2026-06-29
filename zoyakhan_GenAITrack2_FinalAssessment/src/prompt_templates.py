from dataclasses import dataclass
from typing import Dict

from langchain_core.prompts import PromptTemplate


@dataclass(frozen=True)
class TemplateSpec:
    name: str
    prompt: PromptTemplate
    rationale: str


SPECIALTY_REASONING_TEMPLATE = PromptTemplate.from_template(
    """You are a clinical decision-support assistant.
Specialty: {specialty}
Patient summary:
{patient_history}

Question:
{clinical_question}

Retrieved context:
{retrieved_context}

Instructions:
1) Prioritize specialty-relevant clinical reasoning.
2) Keep statements evidence-grounded and concise.
3) Include a "Missing Data" section listing critical unknowns.
4) Do not provide definitive diagnosis; provide decision support.
"""
)

EVIDENCE_STYLE_TEMPLATE = PromptTemplate.from_template(
    """You are generating a {evidence_type} response for clinicians.
Evidence type options: summary | guidelines | citations

Question:
{clinical_question}

Context snippets (with source IDs):
{retrieved_context}

Output format:
- Clinical answer (max {max_answer_tokens} tokens)
- Evidence section:
  - If summary: 3 bullet points
  - If guidelines: key recommendation statements
  - If citations: claims followed by [source_id]
"""
)

SAFETY_UNCERTAINTY_TEMPLATE = PromptTemplate.from_template(
    """You must produce a safe, uncertainty-aware clinical support response.
Patient summary:
{patient_history}
Question:
{clinical_question}
Context:
{retrieved_context}

Rules:
1) Separate "Evidence-backed statements" from "Assumptions".
2) If evidence is weak or conflicting, state uncertainty explicitly.
3) Include "Safety Checks" with labs/vitals/contraindication reminders.
4) End with: "Final clinical decisions require licensed clinician judgment."
"""
)


def get_template_specs() -> Dict[str, TemplateSpec]:
    return {
        "specialty_reasoning": TemplateSpec(
            name="specialty_reasoning",
            prompt=SPECIALTY_REASONING_TEMPLATE,
            rationale=(
                "Token-efficient specialty conditioning with strict response sections "
                "improves consistency and reduces hallucination."
            ),
        ),
        "evidence_style": TemplateSpec(
            name="evidence_style",
            prompt=EVIDENCE_STYLE_TEMPLATE,
            rationale=(
                "Structured output controls answer granularity by evidence type and "
                "improves source-grounded reliability."
            ),
        ),
        "safety_uncertainty": TemplateSpec(
            name="safety_uncertainty",
            prompt=SAFETY_UNCERTAINTY_TEMPLATE,
            rationale=(
                "Explicit uncertainty and safety checks mitigate overconfident responses "
                "for high-stakes clinical use."
            ),
        ),
    }


def demo() -> None:
    template_specs = get_template_specs()
    sample_context = (
        "[GL-NEPH-001] Review renal dosing and monitor creatinine/potassium.\n"
        "[GL-ENDO-001] Consider SGLT2 inhibitor when eGFR criteria are met."
    )
    inputs = {
        "specialty": "nephrology",
        "patient_history": "62M with T2DM, CKD stage 3b, hypertension.",
        "clinical_question": "How should medications be optimized safely?",
        "retrieved_context": sample_context,
        "evidence_type": "guidelines",
        "max_answer_tokens": 220,
    }

    print("=== Prompt Templates ===")
    for spec in template_specs.values():
        print(f"\nTemplate: {spec.name}")
        print(f"Rationale: {spec.rationale}")
        print("Rendered Prompt Preview:")
        print(spec.prompt.format(**inputs))


if __name__ == "__main__":
    demo()
