"""
Symbolic verification subpackage.
Includes AST equation extraction, expression builders, SymPy solving, and step transition verification.
"""

from .equation_extractor import extract_equations
from .equation_builder import build_equation
from .symbolic_solver import simplify_expression, solve_equation, verify_solution, SimplifyResult, SolveResult
from .symbolic_verifier import verify_equation, VerificationResult
from .step_transition_verifier import verify_step_transitions, TransitionVerificationResult, StepTransition

__all__ = [
    "extract_equations",
    "build_equation",
    "simplify_expression",
    "solve_equation",
    "verify_solution",
    "SimplifyResult",
    "SolveResult",
    "verify_equation",
    "VerificationResult",
    "verify_step_transitions",
    "TransitionVerificationResult",
    "StepTransition",
]
