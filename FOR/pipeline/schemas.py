from typing import Literal

from pydantic import BaseModel, Field

Relation = Literal["consistent", "contradictory", "unrelated", "cannot_tell"]
MISMATCH_RELATIONS = {"contradictory", "unrelated"}


class VlmAnalysis(BaseModel):
    # Field order matters: the model generates top to bottom, so the reasoning
    # (relation_reason) comes before the label (caption_image_relation).
    scene_description: str = Field(description="What the image shows")
    visible_text_read_by_model: str = Field(description="Text the model reads in the image, or 'none'")
    imitated_source: str = Field(description="Outlet or agency branding visible in the image, or 'none'")
    relation_reason: str = Field(description="Short reasoning about how image and caption relate")
    caption_image_relation: Relation
    claims: list[str] = Field(description="Checkable factual claims, max 5")

class Statement(BaseModel):
    text: str = Field(description="One atomic, checkable statement")
    when: str = Field(description="YYYY-MM-DD, YYYY-MM, YYYY, or 'unknown'")


class ClaimPlan(BaseModel):
    statements: list[Statement]
    queries: list[str] = Field(description="1 to 3 short web search queries")


class ClaimVerdict(BaseModel):
    # Reasoning comes first so the model thinks before it labels
    evidence_reasoning: str
    verdict: Literal["supported", "refuted", "not_enough_evidence"]
    cited_evidence_ids: list[str]

class ZeroShotOutput(BaseModel):
    # reasoning first, so the label follows the explanation
    explanation: str = Field(description="2 to 4 sentences of reasoning")
    verdict: Literal["genuine", "misleading"]


class ExplanationOut(BaseModel):
    explanation: str