"""Tender analysis fields must survive the model and reach the digest JSON."""

from __future__ import annotations

from datetime import datetime, timezone

from src.export.json_digest import item_to_dict
from src.models import (
    ClassificationResult,
    ContentAnalysis,
    ContentItem,
    ProcessingResult,
    SourceType,
)


def _analysed_item(metadata: dict) -> ContentItem:
    item = ContentItem(
        id="tenders:eis:1",
        source_type=SourceType.RSS,
        title="Поставка ноутбуков",
        url="https://zakupki.gov.ru/1",
        published_at=datetime(2026, 11, 27, tzinfo=timezone.utc),
        metadata=metadata,
        entity_kind="tender",
    )
    item.processing = ProcessingResult(
        classification=ClassificationResult(profile="tender-radar", method="source_override"),
        analysis=ContentAnalysis(
            score=7.0,
            reason="совпадает ОКПД2",
            summary="Лот по нашей категории",
            deadline_at="2026-12-04T10:00:00+03:00",
            fit_reason="Совпадает ОКПД2 и регион",
            red_flags=["заточка под поставщика"],
            required_licenses=["ФСТЭК"],
            estimated_effort="средняя",
        ),
    )
    return item


def test_analysis_model_accepts_tender_fields():
    item = _analysed_item({})
    analysis = item.processing.analysis
    assert analysis.fit_reason == "Совпадает ОКПД2 и регион"
    assert analysis.red_flags == ["заточка под поставщика"]


def test_digest_carries_tender_fields_into_metadata():
    payload = item_to_dict(_analysed_item({}), language="ru-digest", index=0)
    metadata = payload["metadata"]
    assert metadata["fit_reason"] == "Совпадает ОКПД2 и регион"
    assert metadata["red_flags"] == ["заточка под поставщика"]
    assert metadata["required_licenses"] == ["ФСТЭК"]
    assert metadata["estimated_effort"] == "средняя"


def test_connector_deadline_wins_over_the_model():
    payload = item_to_dict(
        _analysed_item({"deadline_at": "2026-12-01T10:00:00+03:00"}),
        language="ru-digest",
        index=0,
    )
    assert payload["metadata"]["deadline_at"] == "2026-12-01T10:00:00+03:00"