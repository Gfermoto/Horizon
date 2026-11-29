"""Control-plane connector bookkeeping must not break config load."""

from src.models import CollectionConfig, Config, AIConfig, SourcesConfig


def test_connectors_accepts_dawnwire_packs_map() -> None:
    cfg = CollectionConfig(
        connectors={
            "active": ["eis"],
            "disabled": ["fabrikant"],
            "packs": {
                "gov": {"label": "Госзакупки", "active": ["eis"], "disabled": []},
                "commercial": {
                    "label": "Коммерция",
                    "active": [],
                    "disabled": ["fabrikant", "b2b_center"],
                },
            },
        }
    )
    assert cfg.connectors["packs"]["gov"]["active"] == ["eis"]


def test_full_config_loads_with_packs() -> None:
    Config(
        ai=AIConfig(provider="openai", model="test", api_key_env="TEST_API_KEY"),
        sources=SourcesConfig(),
        collection=CollectionConfig(
            connectors={
                "active": [],
                "disabled": [],
                "packs": {"gov": {"label": "Гос", "active": [], "disabled": []}},
            }
        ),
    )
