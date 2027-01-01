"""README, docs/results.md and the notebooks quote audited numbers. These tests fail when a quote goes stale."""

import ast
import json
import re
from pathlib import Path

import pytest

from polyglot_asr.config import load_yaml, validate_eval_config

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
AUDIT = json.loads((ROOT / "docs" / "audit_summary.json").read_text(encoding="utf-8"))
DIAGNOSTICS = json.loads((ROOT / "docs" / "diagnostics.json").read_text(encoding="utf-8"))
NOTEBOOKS = {
    path.name: [
        (cell["cell_type"], "".join(cell["source"]))
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]
    ]
    for path in sorted((ROOT / "notebooks").glob("*.ipynb"))
}

MODEL_ROWS = {
    "Whisper zero-shot": "exp0_whisper",
    "exp1": "exp1_attn",
    "exp2": "exp2_all",
    "exp3": "exp3_dora",
    "Qwen3-ASR zero-shot": "exp0_qwen",
    "exp5": "exp5_qwen",
    "exp5b": "exp5b_reg",
    "exp5c": "exp5c_raw",
}
SCORE_COLUMNS = [
    "ASCEND, all 1,197: MER",
    "ASCEND, 373 code-switched: MER",
    "Same 373, English words: WER",
    "FLEURS Chinese: CER",
    "FLEURS Japanese: CER",
    "FLEURS English: WER",
]
NUMBER = r"[+−-]?\d+\.\d+"


def _table(text, first_column, last_column):
    """Rows of the first Markdown table whose header starts and ends with the given columns."""
    lines = text.splitlines()
    for position, line in enumerate(lines):
        header = _cells(line)
        if header[0] == first_column and header[-1] == last_column:
            rows = {}
            for row in lines[position + 2:]:
                if not row.startswith("|"):
                    return header, rows
                rows[_cells(row)[0]] = _cells(row)[1:]
            return header, rows
    raise AssertionError(f"No table from {first_column!r} to {last_column!r}")


def _cells(line):
    return [cell.strip().strip("*`") for cell in line.strip().strip("|").split("|")]


def _number(text):
    return float(text.replace("−", "-").replace(",", ""))


def _audited_scores(key):
    strata = AUDIT["ascend_strata"][key]
    fleurs = AUDIT["fleurs_cross_rescore"][key]
    return [
        strata["all_mer_pct"],
        strata["strata"]["code_switched"]["mer_pct"],
        strata["strata"]["code_switched"]["latin_wer_pct"],
        fleurs["zh_cer_fixed_raw_pct"],
        fleurs["ja_cer_fixed_raw_pct"],
        fleurs["en_wer_fixed_raw_pct"],
    ]


@pytest.mark.parametrize(
    ("text", "models"),
    [
        (README, MODEL_ROWS),
        (RESULTS, MODEL_ROWS),
        (NOTEBOOKS["02_train_ablation.ipynb"][0][1], ["Whisper zero-shot", "Qwen3-ASR zero-shot"]),
    ],
    ids=["readme", "results", "notebook"],
)
def test_score_tables_match_the_audit(text, models):
    header, rows = _table(text, "Model", SCORE_COLUMNS[-1])
    assert header[-6:] == SCORE_COLUMNS
    assert list(rows) == list(models)
    for model, cells in rows.items():
        expected = [f"{value:.2f}" for value in _audited_scores(MODEL_ROWS[model])]
        assert cells[-6:] == expected, model


def _intervals(node):
    """Every bootstrap result below a JSON node as {(low, high): {estimates}}, rounded as in the text."""
    found = {}
    if isinstance(node, dict):
        if "ci95_diff_pct" in node:
            bounds = tuple(round(bound, 2) for bound in node["ci95_diff_pct"])
            found.setdefault(bounds, set()).add(round(node["diff_b_minus_a_pct"], 2))
        for child in node.values():
            for bounds, estimates in _intervals(child).items():
                found.setdefault(bounds, set()).update(estimates)
    return found


@pytest.mark.parametrize("text", [README, RESULTS], ids=["readme", "results"])
def test_quoted_intervals_match_a_bootstrap_result(text):
    known = _intervals({"audit": AUDIT, "diagnostics": DIAGNOSTICS})
    quoted = list(re.finditer(rf"\[({NUMBER}), ({NUMBER})\]", text))
    assert quoted
    for match in quoted:
        estimates = known.get((_number(match[1]), _number(match[2])))
        assert estimates, f"{match[0]} is in neither JSON file"
        # The estimate stands shortly before its interval. "reduces ... by 9.58" drops the sign.
        before = re.findall(NUMBER, text[max(0, match.start() - 170):match.start()])
        assert {abs(value) for value in estimates} & {abs(_number(value)) for value in before}, match[0]


def test_m1_tables_match_the_diagnostics():
    m1 = DIAGNOSTICS["m1_edge"]
    exports = {"CTranslate2 INT8": "ct2_int8", "MLX FP16": "mlx_fp16", "MLX 4-bit": "mlx_4bit"}
    fields = {
        "Disk (MB)": ("disk_mb", ",.1f"),
        "Peak memory (MB)": ("peak_rss_mb", ",.1f"),
        "Cold load (s)": ("cold_load_s", ".2f"),
        "Inference time (s)": ("inference_s", ".1f"),
        "Real-time factor": ("rtf", ".3f"),
    }

    def expected(field, key):
        if field == "MER (%)":
            return f"{m1['mer_pct'][key]:.2f}"
        if field == "Substitutions / deletions / insertions":
            edits = m1["backends"][key]["edits"]
            return f"{edits['substitutions']} / {edits['deletions']} / {edits['insertions']}"
        name, spec = fields[field]
        return format(m1["backends"][key][name], spec)

    header, rows = _table(README, "Export", "MER (%)")
    assert list(rows) == list(exports)
    for export, cells in rows.items():
        for field, cell in list(zip(header[1:], cells))[1:]:
            assert cell == expected(field, exports[export]), (export, field)

    start = RESULTS.index("## 6. Local inference on an Apple M1")
    header, rows = _table(RESULTS[start:], "", "MLX 4-bit")
    assert header[1:] == list(exports)
    for field in (*fields, "MER (%)", "Substitutions / deletions / insertions"):
        assert rows[field] == [expected(field, key) for key in exports.values()], field


def _python_source(cell):
    """A notebook cell with its shell lines and magics replaced, so that ast can read it."""
    lines, in_shell = [], False
    for line in cell.splitlines():
        if in_shell or line.lstrip().startswith(("!", "%")):
            lines.append("" if in_shell else line[: len(line) - len(line.lstrip())] + "pass")
            in_shell = line.endswith("\\")
        else:
            lines.append(line)
    return "\n".join(lines)


def _assignments(name):
    """(target source, value node) of every assignment in the code cells of a notebook."""
    for cell_type, source in NOTEBOOKS[name]:
        if cell_type == "code":
            for node in ast.walk(ast.parse(_python_source(source))):
                if isinstance(node, ast.Assign):
                    yield ast.unparse(node.targets[0]), node.value


@pytest.mark.parametrize("name", list(NOTEBOOKS))
def test_notebooks_use_existing_configs_and_valid_model_entries(name):
    text = "\n".join(source for _, source in NOTEBOOKS[name])
    assert "|| true" not in text, "A failed installation must stay visible"
    for path in re.findall(r"configs/[\w.]+\.yaml", text):
        assert (ROOT / path).is_file(), path

    for target, value in _assignments(name):
        if target in {"EXP", "QWEN_EXP", "BEST_EXP"}:
            assert (ROOT / "configs" / f"{ast.literal_eval(value)}.yaml").is_file(), target
        elif target == "eval_cfg['models']":
            config = load_yaml(ROOT / "configs" / "exp0_baseline.yaml")
            config["models"] = [
                {
                    ast.literal_eval(key): item.value if isinstance(item, ast.Constant) else "set at run time"
                    for key, item in zip(entry.keys, entry.values)
                }
                for entry in value.elts
            ]
            validate_eval_config(config)
