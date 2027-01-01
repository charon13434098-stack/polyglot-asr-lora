import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def figures():
    spec = importlib.util.spec_from_file_location("generate_figures", ROOT / "scripts/generate_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _published(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def test_committed_figures_were_drawn_from_the_current_numbers(figures):
    overview = figures.overview_data(_published(figures.AUDIT_JSON))
    edge = figures.edge_data(_published(figures.DIAGNOSTICS_JSON))
    assert figures.embedded_digest(ROOT / figures.OVERVIEW_PNG) == figures.digest(overview)
    assert figures.embedded_digest(ROOT / figures.EDGE_PNG) == figures.digest(edge)


def test_overview_headline_follows_from_the_intervals(figures):
    data = figures.overview_data(_published(figures.AUDIT_JSON))
    assert data["recipes_without_significant_loss"] == ["exp5c"]
    for model in figures.RECIPES:
        assert data["ascend"][model][0] < data["ascend"][figures.ROWS[model][0]][0]


def test_every_interval_fits_inside_its_panel(figures):
    data = figures.overview_data(_published(figures.AUDIT_JSON))
    for suite, (_, (left, right)) in figures.LANGUAGES.items():
        for intervals in data["fleurs"][suite].values():
            assert all(left <= low and high <= right for _, low, high in intervals)


def test_digest_changes_with_the_data_and_is_absent_from_other_pngs(figures, tmp_path):
    data = figures.edge_data(_published(figures.DIAGNOSTICS_JSON))
    changed = json.loads(json.dumps(data))
    changed["rows"]["ct2_int8"][0] += 1
    assert figures.digest(changed) != figures.digest(data)
    plain = tmp_path / "plain.png"
    plain.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x00IEND\xaeB`\x82")
    assert figures.embedded_digest(plain) is None
