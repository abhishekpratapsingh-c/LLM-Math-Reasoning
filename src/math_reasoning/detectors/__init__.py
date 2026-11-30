"""
Reasoning error detection subpackage.
Includes LLM zero-shot detector, improved taxonomy-guided CoT detector, problem pattern classifiers, and neuro-symbolic hybrid fusion.
"""

from .llm_error_detector import detect_reasoning_error_llm, LLMErrorDetection
from .llm_improved_detector import detect_reasoning_error_improved, LLMImprovedErrorDetection
from .hybrid_error_detector import HybridPrediction, fuse_predictions
from .reasoning_error_detector import detect_reasoning_errors, DetectedIssue, ReasoningErrorReport
from .problem_patterns import classify_problem, PatternMatchResult

__all__ = [
    "detect_reasoning_error_llm",
    "LLMErrorDetection",
    "detect_reasoning_error_improved",
    "LLMImprovedErrorDetection",
    "HybridPrediction",
    "fuse_predictions",
    "detect_reasoning_errors",
    "DetectedIssue",
    "ReasoningErrorReport",
    "classify_problem",
    "PatternMatchResult",
]
