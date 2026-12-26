"""Evaluation runners and Markdown report generation."""

from polyglot_asr.eval.report import build_comparison_markdown, save_eval_summary
from polyglot_asr.eval.runner import run_eval_config

__all__ = [
    "build_comparison_markdown",
    "run_eval_config",
    "save_eval_summary",
]
