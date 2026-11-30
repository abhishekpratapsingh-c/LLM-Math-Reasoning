"""

import os
import sys

_pkg_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_pkg_dir, "..", ".."))
for _p in (
    _project_root,
    os.path.join(_pkg_dir, "symbolic"),
    os.path.join(_pkg_dir, "detectors"),
    os.path.join(_pkg_dir, "pipeline"),
    os.path.join(_pkg_dir, "feedback"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)
math_reasoning
==============
A Neuro-Symbolic Framework Combining Large Language Models with Computer Algebra Verification
for Mathematical Reasoning Error Detection.
"""

import os
import sys

_pkg_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_pkg_dir, "..", ".."))
for _p in (
    _project_root,
    os.path.join(_pkg_dir, "symbolic"),
    os.path.join(_pkg_dir, "detectors"),
    os.path.join(_pkg_dir, "pipeline"),
    os.path.join(_pkg_dir, "feedback"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .symbolic import (
    simplify_expression,
    solve_equation,
    verify_equation,
    verify_solution,
    verify_step_transitions,
    extract_equations,
    build_equation,
)
from .detectors import (
    detect_reasoning_error_llm,
    detect_reasoning_error_improved,
    fuse_predictions,
    detect_reasoning_errors,
    classify_problem,
)
from .pipeline import (
    extract_reasoning_steps,
    structure_reasoning_steps,
    verify_structured_reasoning,
    solve_problem,
)
from .feedback import (
    generate_reasoning_feedback,
    generate_verification_report,
    format_markdown_report,
)

__version__ = "1.0.0"

__all__ = [
    "simplify_expression",
    "solve_equation",
    "verify_equation",
    "verify_solution",
    "verify_step_transitions",
    "extract_equations",
    "build_equation",
    "detect_reasoning_error_llm",
    "detect_reasoning_error_improved",
    "fuse_predictions",
    "detect_reasoning_errors",
    "classify_problem",
    "extract_reasoning_steps",
    "structure_reasoning_steps",
    "verify_structured_reasoning",
    "solve_problem",
    "generate_reasoning_feedback",
    "generate_verification_report",
    "format_markdown_report",
]
