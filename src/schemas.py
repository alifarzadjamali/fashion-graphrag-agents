"""Typed records passed between the agents."""

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class VisualAnalysis:
    palette: list[str]
    color_confidence: float
    image_quality: float
    needs_caption: bool
    caption: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Suggestion:
    """One styling claim and the rule ids it relies on."""

    text: str
    rule_ids: list[str]


@dataclass(frozen=True)
class Answer:
    summary: str
    suggestions: list[Suggestion]
    stylist: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CriticReport:
    verdict: str
    supported_claim_rate: float
    unsupported: list[str] = field(default_factory=list)
    feedback: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
