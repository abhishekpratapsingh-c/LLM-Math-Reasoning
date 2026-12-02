"""
step_structurer.py
------------------
Phase 3: Automatic Error Detection in LLM Reasoning.
Objective 20: Structured Mathematical Representation.

Converts intermediate reasoning steps extracted by step_extractor.py into
structured mathematical representations prepared for symbolic verification (Objective 21).
Distinguishes arithmetic equalities, labeled equalities, algebraic equations,
natural-language formulas, and standalone arithmetic expressions.
Preserves original text, LHS/RHS components, step order, and unparseable/ambiguous expressions.
"""

from dataclasses import dataclass, field
import ast
import os
import re
import sys
from typing import List, Optional, Dict, Any, Union

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from math_reasoning.pipeline.step_extractor import ExtractedReasoning, ReasoningStep, extract_reasoning_steps
    from math_reasoning.symbolic.equation_extractor import _preprocess_text, _clean_token, _strip_units
    from math_reasoning.symbolic.symbolic_verifier import _clean_side
except ImportError:
    from step_extractor import ExtractedReasoning, ReasoningStep, extract_reasoning_steps
    from equation_extractor import _preprocess_text, _clean_token, _strip_units
    from symbolic_verifier import _clean_side


@dataclass
class StructuredExpression:
    """Represents a single structured mathematical statement extracted from a reasoning step."""
    step_number: int                          # Source step number (1, 2, 3...)
    expression_type: str                      # 'arithmetic_equality', 'labeled_equality', 'algebraic_equality',
                                              # 'natural_language_formula', 'standalone_expression', 'unsupported'
    raw_text: str                             # Original raw snippet / clause
    lhs_raw: Optional[str] = None             # Raw left-hand side if equality
    rhs_raw: Optional[str] = None             # Raw right-hand side if equality
    lhs_normalized: Optional[str] = None      # Normalized LHS expression for verification
    rhs_normalized: Optional[str] = None      # Normalized RHS expression for verification
    normalized_equation: Optional[str] = None # Full normalized equation (e.g. "3 * 40 = 120") if applicable
    is_equality: bool = False                 # True if an explicit '=' operator is present
    is_valid_syntax: bool = False             # True if mathematical portion parses with valid AST
    label: Optional[str] = None               # Natural-language label or variable name on LHS
    unsupported_reason: Optional[str] = None  # Reason why expression cannot be normalized or verified

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_number": self.step_number,
            "expression_type": self.expression_type,
            "raw_text": self.raw_text,
            "lhs_raw": self.lhs_raw,
            "rhs_raw": self.rhs_raw,
            "lhs_normalized": self.lhs_normalized,
            "rhs_normalized": self.rhs_normalized,
            "normalized_equation": self.normalized_equation,
            "is_equality": self.is_equality,
            "is_valid_syntax": self.is_valid_syntax,
            "label": self.label,
            "unsupported_reason": self.unsupported_reason,
        }


@dataclass
class StructuredStep:
    """Represents an extracted reasoning step with its ordered mathematical expressions."""
    step_number: int
    step_header: str
    original_text: str
    expressions: List[StructuredExpression] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_number": self.step_number,
            "step_header": self.step_header,
            "original_text": self.original_text,
            "expressions": [e.to_dict() for e in self.expressions],
        }


@dataclass
class StructuredReasoning:
    """Top-level container holding structured mathematical representations of all reasoning steps."""
    raw_response: str
    steps: List[StructuredStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    final_answer_raw: Optional[str] = None
    total_expressions: int = 0
    unsupported_expressions: int = 0
    status: str = "success"                   # 'success', 'empty_response', 'no_steps_found', 'malformed'
    explanation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_response": self.raw_response,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "final_answer_raw": self.final_answer_raw,
            "total_expressions": self.total_expressions,
            "unsupported_expressions": self.unsupported_expressions,
            "status": self.status,
            "explanation": self.explanation,
        }


def _check_ast_validity(expr_str: str) -> bool:
    """Checks whether an expression string can be safely parsed by Python's eval AST."""
    if not expr_str or not expr_str.strip():
        return False
    try:
        tree = ast.parse(expr_str.strip(), mode="eval")
        # Ensure it contains supported expression nodes
        return isinstance(tree, ast.Expression)
    except Exception:
        return False


def _is_single_identifier(text: str) -> bool:
    """Checks whether text is a valid single Python identifier/variable name."""
    s = text.strip()
    return bool(re.match(r"^[a-zA-Z_]\w*$", s))


def _is_quantity_with_units(s: str) -> bool:
    """Checks if a string is a numeric quantity followed by units, e.g. '15 meters', '$40', '5 kg'."""
    return bool(re.match(r"^[$\u20b9€£¥]?\s*\d+(?:\.\d+)?\s*[a-zA-Z]+(?:/[a-zA-Z]+)?$", s.strip()))


def _is_label_candidate(s: str) -> bool:
    """
    Determines whether an LHS candidate represents a natural-language or indexed label
    (e.g. 'Cost 1', 'Cost of notebooks', 'Group 2', 'Total', 'Item A', 'Calculate ... Cost 1')
    rather than a mathematical calculation or equation side.
    """
    clean = s.strip()
    if not clean:
        return False
    # A label must start with an alphabetic character or underscore
    if not re.match(r"^[a-zA-Z_]", clean):
        return False
    # If it contains explicit arithmetic operators, it is a calculation/equation
    if re.search(r"[+*^×÷/%]", clean) or re.search(r"(?<=\d)\s*-\s*|(?<=\w)\s*-\s*(?=\d)", clean):
        return False
    # If it contains parentheses with math operators
    if "(" in clean and ")" in clean and re.search(r"[+\-*/^×÷]", clean):
        return False
    # Pure numeric constant (e.g. '60', '120') is arithmetic, not a label
    if re.match(r"^-?\d+(?:\.\d+)?$", clean):
        return False
    # Number with units (e.g. '15 meters') is a quantity, not a label
    if _is_quantity_with_units(clean):
        return False
    return True


def _extract_label_identifier(s: str) -> str:
    """
    Extracts the cleanest label identifier from a descriptive or indexed label clause.
    e.g. 'Calculate cost of first group Cost 1' -> 'Cost 1'
    e.g. 'Calculate total revenue Total' -> 'Total'
    e.g. 'Cost of notebooks' -> 'Cost of notebooks'
    e.g. 'Cost 1' -> 'Cost 1'
    """
    clean = s.strip()
    # Strip leading step prefixes e.g. 'Step 1:', '1)', '1.'
    clean = re.sub(r"^(?:step\s*\d+\s*[:.)-]?|\d+[\).]\s*)\s*", "", clean, flags=re.IGNORECASE).strip()
    # Strip leading narrative verbs e.g. 'Calculate the', 'Compute', 'Find the'
    clean_no_verb = re.sub(r"^(?:calculate|compute|find|determine|evaluate|solve\s+for|get)\s+(?:the\s+)?", "", clean, flags=re.IGNORECASE).strip()
    # If already a clean identifier or indexed identifier e.g. 'Cost 1', 'Total', 'Item 2', 'x'
    if re.match(r"^[a-zA-Z_]\w*(?:\s+\d+)?$", clean_no_verb):
        return clean_no_verb
    # If narrative prefix is followed by a capitalized identifier / indexed identifier e.g. 'cost of first group Cost 1'
    m = re.search(r"\b([A-Z][a-zA-Z_]*(?:\s+\d+)?)$", clean_no_verb)
    if m and len(clean_no_verb) > len(m.group(1)):
        prefix = clean_no_verb[:m.start()].strip()
        if re.search(r"\b(?:calculate|compute|find|determine|evaluate|total|cost|revenue|group|item|step|first|second|third)\b", prefix, re.IGNORECASE):
            return m.group(1)
    return clean_no_verb if clean_no_verb else clean


def _normalize_clause_colons(clause: str) -> str:
    """
    Normalizes clauses containing colons before an equation, e.g.:
    'Cost of notebooks: 3 * 40 = 120' -> 'Cost of notebooks = 3 * 40 = 120'
    'Cost 1: 4 * 15 = 60' -> 'Cost 1 = 4 * 15 = 60'
    'Total: 120 + 30 = 150' -> 'Total = 120 + 30 = 150'
    while preserving step headers like 'Step 1: 3 * 40 = 120'.
    """
    s = clause.strip()
    step_m = re.match(r"^(?:step\s*\d+\s*[:.)-]?|\d+[\).]\s*)\s*", s, flags=re.IGNORECASE)
    prefix = ""
    rest = s
    if step_m:
        prefix = s[:step_m.end()]
        rest = s[step_m.end():]
    label_colon_m = re.match(r"^([a-zA-Z_][\w\s]*?):\s*([^:=]+=.+)$", rest)
    if label_colon_m:
        label = label_colon_m.group(1).strip()
        eq = label_colon_m.group(2).strip()
        if not re.search(r"[+\-*/^×÷]", label):
            return f"{prefix}{label} = {eq}"
    return s


def _clean_token_preserving_math(token: str) -> str:
    """Strips markdown bold, italics, backticks, leading bullets from edges while preserving math operators like '**'."""
    t = token.strip()
    while t.startswith("**") and t.endswith("**") and len(t) >= 4:
        t = t[2:-2].strip()
    while t.startswith("__") and t.endswith("__") and len(t) >= 4:
        t = t[2:-2].strip()
    while t.startswith("`") and t.endswith("`") and len(t) >= 2:
        t = t[1:-1].strip()
    t = re.sub(r"^[\*\•\–\—\s]+", "", t).strip()
    t = re.sub(r"^\-\s+", "", t).strip()
    while t and t[-1] in ".,;:!?":
        t = t[:-1].strip()
    return t.strip()


def _clean_math_expression(raw_expr: str) -> str:
    """
    Cleans arithmetic and algebraic expressions: strips currency symbols, normalizes operators,
    unescapes LaTeX, inserts implicit multiplication for algebraic variables (e.g. '2x' -> '2 * x'),
    removes unit words (e.g. '15 mi/day * 5 days' -> '15 * 5'), and formats caret exponents.
    """
    if not raw_expr:
        return ""
    prep = _preprocess_text(raw_expr)
    side_clean = _clean_side(prep)
    # If the expression already forms a syntactically valid AST expression (e.g. '2 * x + 5', 'x**2'),
    # preserve it directly without stripping variables as if they were units.
    if _check_ast_validity(side_clean):
        return re.sub(r"\s+", " ", side_clean).strip()
    # Normalize implicit multiplication strictly between numbers/parentheses and single-letter algebraic
    # variables (e.g. '2x' -> '2 * x', '2x/2' -> '2 * x/2', '3y^2' -> '3 * y**2', '2(x+1)' -> '2 * (x+1)')
    # without turning multi-letter unit words like '15 mi/day' or '5 days' into variables.
    alg_cand = re.sub(r"(?<=\d)([a-zA-Z])\b(?![a-zA-Z]|/[a-zA-Z])", r" * \1", side_clean)
    alg_cand = re.sub(r"(?<=\d)\s*\(", r" * (", alg_cand)
    alg_cand = re.sub(r"\)\s*(?=[0-9(]|[a-zA-Z]\b(?![a-zA-Z]|/[a-zA-Z]))", r") * ", alg_cand)
    if _check_ast_validity(alg_cand):
        return re.sub(r"\s+", " ", alg_cand).strip()
    # Otherwise strip unit words while preserving operators and numbers
    units_clean = _strip_units(side_clean)
    # Final cleanup of extraneous spaces
    cleaned = re.sub(r"\s+", " ", units_clean).strip()
    return cleaned


_IMPLICATION_ARROW_PATTERN = re.compile(
    r"(?:\\+(?:quad|qquad|,|;|\s)*)?(?:\\+(?:Longleftrightarrow|Longrightarrow|Leftrightarrow|Rightarrow|iff|implies|longrightarrow|rightarrow|mapsto|to)\b|<==>|==>|=>|->|\u27f9|\u21d2|\u27f6|\u2192|\u27fa|\u21d4)(?:\\+(?:quad|qquad|,|;|\s)*)?"
)


def _split_line_into_clauses(line: str) -> List[str]:
    """
    Splits a textual step line into independent mathematical clauses when multiple
    statements/equations are concatenated with sentence punctuation, implication arrows, or conjunctions.
    e.g. '2*x + 5 = 15. This gives 2*x = 10.' -> ['2*x + 5 = 15', 'This gives 2*x = 10']
    e.g. '2x + 4 - 4 = 24 - 4 \\Longrightarrow 2x = 20' -> ['2x + 4 - 4 = 24 - 4', '2x = 20']
    e.g. 'l = 15 meters and w = 7 meters' -> ['l = 15 meters', 'w = 7 meters']
    e.g. '3*x = 12, so x = 4' -> ['3*x = 12', 'x = 4']
    e.g. 'x = 5, y = 10' -> ['x = 5', 'y = 10']
    """
    line_clean = _preprocess_text(line).strip()
    if not line_clean:
        return []

    # Remove standalone LaTeX display delimiter lines that became empty after preprocessing
    if not line_clean:
        return []

    # 1. Split on implication arrows (e.g. =>, ->, \Longrightarrow, \Rightarrow, ⇒)
    arrow_parts = _IMPLICATION_ARROW_PATTERN.split(line_clean)

    # 2. Split on sentence boundaries where a period is followed by capital letter/word/digit/paren
    sentences = []
    for part in arrow_parts:
        part_strip = part.strip()
        if not part_strip:
            continue
        sub_sents = re.split(r'(?<=\w|\d|\))\.\s+(?=[A-Za-z0-9(\-\[])', part_strip)
        sentences.extend(sub_sents)

    clauses = []

    # Pattern matching conjunctions between separate equations
    conj_pattern = (
        r'(?:[,;]\s*(?:so|then|where|which\s+gives?|which\s+means?|to\s+get|yielding)\s+'
        r'|;\s*'
        r'|,\s*(?=(?:[a-zA-Z_]\w*\s+){0,2}[a-zA-Z_]\w*\s*=)'
        r'|\b\s+and\s+(?=(?:[a-zA-Z_]\w*\s+){0,3}[a-zA-Z_]\w*\s*=))'
    )

    for s in sentences:
        s_clean = s.strip()
        if "=" in s_clean:
            # Check if this sentence has multiple equal signs separated by conjunctions or commas
            sub_clauses = re.split(conj_pattern, s_clean, flags=re.IGNORECASE)
            for sc in sub_clauses:
                sc_clean = sc.strip().rstrip('.')
                if sc_clean:
                    clauses.append(sc_clean)
        else:
            clauses.append(s_clean)

    return clauses


def _structure_equality_clause(step_num: int, clause: str) -> List[StructuredExpression]:
    """
    Parses an equality clause (e.g. 'Cost = 3 * 40 = 120') into structured expressions.
    Decomposes chained equalities into adjacent pairwise relationships.
    """
    expressions: List[StructuredExpression] = []
    # Normalize colons that introduce equations (e.g. 'Cost 1: 4 * 15 = 60' -> 'Cost 1 = 4 * 15 = 60')
    normalized_clause = _normalize_clause_colons(clause)
    # Split on '='
    parts = normalized_clause.split("=")
    if len(parts) < 2:
        return expressions

    for i in range(len(parts) - 1):
        raw_lhs = parts[i].strip()
        raw_rhs = parts[i + 1].strip()

        # Clean token wrappers while preserving math operators (like '**')
        cand_lhs = _clean_token_preserving_math(raw_lhs)
        cand_rhs = _clean_token_preserving_math(raw_rhs)

        # Remove leading conjunctions or step headings from LHS (e.g. 'Step 1:', 'So', 'Therefore', 'Let')
        cand_lhs = re.sub(r"^(?:step\s*\d+\s*[:.)-]?|let|so|then|and|therefore|we\s+have)\s+", "", cand_lhs, flags=re.IGNORECASE).strip()
        # Clean narrative phrasing prefixes that introduce a mathematical term
        # e.g. "Dividing by 2 yields x" -> "x", "Divide both sides by 2 to get x" -> "x", "Subtract 5 to get 2*x" -> "2*x"
        cand_lhs = re.sub(r"^.*?\b(?:yields?|to\s+get|we\s+get|gives?|obtains?|we\s+obtain|which\s+gives?|which\s+means?|simplifies\s+to|so|then|therefore|we\s+have|this\s+gives)\s+", "", cand_lhs, flags=re.IGNORECASE).strip()
        # Strip trailing parenthetical narrative comments from RHS (e.g. '5 (since y = 10)' -> '5')
        # Only strip when parenthetical contains multi-letter narrative words, never math like '((20)/(2))' or '(x + 1)'
        cand_rhs = re.sub(r"\s*\([^)]*[a-zA-Z]{2,}[^)]*\)$", "", cand_rhs).strip()
        pair_raw_text = f"{raw_lhs} = {raw_rhs}"

        # 1. Check if both sides are purely natural-language text (no digits on either side)
        has_digit_lhs = bool(re.search(r"\d", cand_lhs))
        has_digit_rhs = bool(re.search(r"\d", cand_rhs))

        # Check if LHS is a single identifier, an indexed/descriptive label, or a mathematical expression
        if _is_single_identifier(cand_lhs):
            norm_lhs = cand_lhs
            lhs_is_ast = True
            is_lhs_label = True
            clean_label = cand_lhs
        elif _is_label_candidate(cand_lhs):
            # Descriptive or indexed label (e.g. 'Cost 1', 'Cost of notebooks', 'Item 2', 'Total revenue')
            clean_label = _extract_label_identifier(cand_lhs)
            norm_lhs = None
            lhs_is_ast = False
            is_lhs_label = True
        else:
            norm_lhs = _clean_math_expression(cand_lhs)
            lhs_is_ast = _check_ast_validity(norm_lhs)
            is_lhs_label = False
            clean_label = None

        norm_rhs = _clean_math_expression(cand_rhs)
        rhs_is_ast = _check_ast_validity(norm_rhs)

        # Case A: Both sides have no digits and are conceptual / natural-language phrases
        if not has_digit_lhs and not has_digit_rhs and not (_is_single_identifier(cand_lhs) and _is_single_identifier(cand_rhs)):
            expressions.append(
                StructuredExpression(
                    step_number=step_num,
                    expression_type="natural_language_formula",
                    raw_text=pair_raw_text,
                    lhs_raw=raw_lhs,
                    rhs_raw=raw_rhs,
                    lhs_normalized=None,
                    rhs_normalized=None,
                    normalized_equation=None,
                    is_equality=True,
                    is_valid_syntax=False,
                    label=cand_lhs,
                    unsupported_reason="Natural-language formula: terms are conceptual phrases rather than numeric or algebraic expressions.",
                )
            )
            continue

        # Case B: LHS is not valid AST
        if not lhs_is_ast:
            # Check if cand_lhs was an attempted arithmetic expression that failed parsing (e.g. "3 * (40 +")
            if re.search(r"[+\-*/^×÷()]", cand_lhs) and not is_lhs_label:
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="unsupported",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=None,
                        rhs_normalized=norm_rhs if rhs_is_ast else None,
                        normalized_equation=None,
                        is_equality=True,
                        is_valid_syntax=False,
                        label=cand_lhs,
                        unsupported_reason="LHS contains invalid or unparseable mathematical syntax.",
                    )
                )
                continue

            # Otherwise, LHS is a descriptive natural-language label like "Cost of notebooks" or "Total cost"
            target_label = clean_label if clean_label else cand_lhs
            if rhs_is_ast:
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="labeled_equality",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=None,
                        rhs_normalized=norm_rhs,
                        normalized_equation=f"{target_label} = {norm_rhs}",
                        is_equality=True,
                        is_valid_syntax=True,
                        label=target_label,
                        unsupported_reason="LHS is a multi-word natural-language label; RHS is valid mathematical expression.",
                    )
                )
            else:
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="unsupported",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=None,
                        rhs_normalized=None,
                        normalized_equation=None,
                        is_equality=True,
                        is_valid_syntax=False,
                        label=target_label,
                        unsupported_reason="Neither LHS nor RHS could be parsed as valid mathematical syntax.",
                    )
                )
            continue

        # Case C: LHS is a valid AST expression (either single variable 'x' or arithmetic '3 * 40')
        if lhs_is_ast and rhs_is_ast:
            lhs_has_letters = bool(re.search(r"[a-zA-Z]", norm_lhs))
            rhs_has_letters = bool(re.search(r"[a-zA-Z]", norm_rhs))

            if not lhs_has_letters and not rhs_has_letters:
                # Pure arithmetic equality: e.g. "3 * 40 = 120"
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="arithmetic_equality",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=norm_lhs,
                        rhs_normalized=norm_rhs,
                        normalized_equation=f"{norm_lhs} = {norm_rhs}",
                        is_equality=True,
                        is_valid_syntax=True,
                        label=None,
                        unsupported_reason=None,
                    )
                )
            elif _is_single_identifier(norm_lhs) and not rhs_has_letters:
                # Variable assignment: e.g. "x = 120"
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="labeled_equality",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=norm_lhs,
                        rhs_normalized=norm_rhs,
                        normalized_equation=f"{norm_lhs} = {norm_rhs}",
                        is_equality=True,
                        is_valid_syntax=True,
                        label=norm_lhs,
                        unsupported_reason=None,
                    )
                )
            else:
                # Algebraic equation: e.g. "2 * x + 5 = 15"
                expressions.append(
                    StructuredExpression(
                        step_number=step_num,
                        expression_type="algebraic_equality",
                        raw_text=pair_raw_text,
                        lhs_raw=raw_lhs,
                        rhs_raw=raw_rhs,
                        lhs_normalized=norm_lhs,
                        rhs_normalized=norm_rhs,
                        normalized_equation=f"{norm_lhs} = {norm_rhs}",
                        is_equality=True,
                        is_valid_syntax=True,
                        label=norm_lhs if _is_single_identifier(norm_lhs) else None,
                        unsupported_reason=None,
                    )
                )
            continue

        # Case D: LHS is valid AST but RHS is not
        expressions.append(
            StructuredExpression(
                step_number=step_num,
                expression_type="unsupported",
                raw_text=pair_raw_text,
                lhs_raw=raw_lhs,
                rhs_raw=raw_rhs,
                lhs_normalized=norm_lhs if lhs_is_ast else None,
                rhs_normalized=norm_rhs if rhs_is_ast else None,
                normalized_equation=None,
                is_equality=True,
                is_valid_syntax=False,
                label=cand_lhs,
                unsupported_reason="RHS contains invalid or unparseable mathematical syntax.",
            )
        )

    return expressions


def _detect_standalone_expression(step_num: int, line_text: str) -> Optional[StructuredExpression]:
    """
    Detects whether a non-equality line contains a standalone arithmetic/algebraic expression
    (e.g., '3 * 40 + 2 * 15' or '(120 + 30) / 2').
    """
    clean_line = line_text.strip()
    if not clean_line or "=" in clean_line:
        return None

    # Line must have digits and arithmetic operators
    has_digit = bool(re.search(r"\d", clean_line))
    has_operator = bool(re.search(r"[+\-*/^×÷]", clean_line))
    if not (has_digit and has_operator):
        return None

    # Check for sentence-like narrative patterns that happen to mention a number and operator
    # e.g. "The shopkeeper buys 3 notebooks at ₹40 each."
    words = re.findall(r"\b[a-zA-Z]{2,}\b", clean_line)
    if len(words) >= 4:
        # High word count indicates descriptive narrative prose
        return None

    norm_expr = _clean_math_expression(clean_line)
    if _check_ast_validity(norm_expr):
        return StructuredExpression(
            step_number=step_num,
            expression_type="standalone_expression",
            raw_text=clean_line,
            lhs_raw=None,
            rhs_raw=clean_line,
            lhs_normalized=None,
            rhs_normalized=norm_expr,
            normalized_equation=None,
            is_equality=False,
            is_valid_syntax=True,
            label=None,
            unsupported_reason=None,
        )

    return None


def structure_reasoning_steps(extracted_reasoning: Union[ExtractedReasoning, str, Dict[str, Any]]) -> StructuredReasoning:
    """
    Converts intermediate reasoning steps into structured mathematical representations.

    Parameters
    ----------
    extracted_reasoning : ExtractedReasoning, str, or dict
        Extracted reasoning output from step_extractor.py, or a raw textual response.

    Returns
    -------
    StructuredReasoning
        Dataclass containing the structured steps, mathematical expressions,
        LHS/RHS separations, and classification summaries.
    """
    # 1. Coerce input to ExtractedReasoning
    if isinstance(extracted_reasoning, str):
        er = extract_reasoning_steps(extracted_reasoning)
    elif isinstance(extracted_reasoning, dict):
        raw_resp = extracted_reasoning.get("raw_response", "")
        er = extract_reasoning_steps(raw_resp)
    elif isinstance(extracted_reasoning, ExtractedReasoning) or type(extracted_reasoning).__name__ == "ExtractedReasoning":
        er = extracted_reasoning
    else:
        return StructuredReasoning(
            raw_response="",
            steps=[],
            status="empty_response",
            explanation="Invalid input type provided to structure_reasoning_steps.",
        )

    if er.status == "empty_response":
        return StructuredReasoning(
            raw_response=er.raw_response,
            steps=[],
            final_answer=er.final_answer,
            final_answer_raw=er.final_answer_raw,
            status="empty_response",
            explanation=er.explanation,
        )

    if er.status == "no_steps_found":
        return StructuredReasoning(
            raw_response=er.raw_response,
            steps=[],
            final_answer=er.final_answer,
            final_answer_raw=er.final_answer_raw,
            status="no_steps_found",
            explanation=er.explanation,
        )

    structured_steps: List[StructuredStep] = []
    total_expr_count = 0
    unsupported_expr_count = 0

    for step in er.steps:
        step_expressions: List[StructuredExpression] = []

        # Collapse multiline display math blocks \[ ... \] into single lines so split equations stay together
        step_body = re.sub(
            r"\\\[([\s\S]*?)\\\]",
            lambda m: " " + " ".join(part.strip() for part in m.group(1).splitlines() if part.strip()) + " ",
            step.text,
        )

        # Process lines in the step
        for line in step_body.splitlines():
            line_str = line.strip()
            if not line_str:
                continue

            # Skip pure markdown headers like '**Step 1: ...**' unless they contain explicit equalities
            if re.match(r"^\s*(?:#{1,6}\s*)?(?:\*\*|\*|__)?\s*Step\s+\d+", line_str, re.IGNORECASE) and "=" not in line_str:
                continue

            # Split line into mathematical clauses if multiple equations exist
            clauses = _split_line_into_clauses(line_str)
            for clause in clauses:
                if "=" in clause:
                    eqs = _structure_equality_clause(step.step_number, clause)
                    step_expressions.extend(eqs)
                else:
                    standalone = _detect_standalone_expression(step.step_number, clause)
                    if standalone:
                        step_expressions.append(standalone)

        total_expr_count += len(step_expressions)
        unsupported_expr_count += sum(1 for e in step_expressions if e.expression_type in ("unsupported", "natural_language_formula"))

        structured_steps.append(
            StructuredStep(
                step_number=step.step_number,
                step_header=step.step_header,
                original_text=step.text,
                expressions=step_expressions,
            )
        )

    explanation = (
        f"Successfully structured {len(structured_steps)} steps containing "
        f"{total_expr_count} mathematical expressions "
        f"({total_expr_count - unsupported_expr_count} valid/verifiable, "
        f"{unsupported_expr_count} natural-language/unsupported)."
    )

    return StructuredReasoning(
        raw_response=er.raw_response,
        steps=structured_steps,
        final_answer=er.final_answer,
        final_answer_raw=er.final_answer_raw,
        total_expressions=total_expr_count,
        unsupported_expressions=unsupported_expr_count,
        status="success" if er.status == "success" else er.status,
        explanation=explanation,
    )


if __name__ == "__main__":
    demo_gemini_response = (
        "To find the total cost of the items purchased by the shopkeeper, we follow these steps:\n\n"
        "**Step 1: Calculate the total cost of the notebooks.**\n"
        "The shopkeeper buys 3 notebooks at ₹40 each.\n"
        "Cost of notebooks = Number of notebooks × Cost per notebook\n"
        "Cost of notebooks = 3 × ₹40\n"
        "Cost of notebooks = ₹120\n\n"
        "**Step 2: Calculate the total cost of the pens.**\n"
        "The shopkeeper buys 2 pens at ₹15 each.\n"
        "Cost of pens = Number of pens × Cost per pen\n"
        "Cost of pens = 2 × ₹15\n"
        "Cost of pens = ₹30\n\n"
        "**Step 3: Calculate the total cost of all items.**\n"
        "Total cost = Cost of notebooks + Cost of pens\n"
        "Total cost = ₹120 + ₹30\n"
        "Total cost = ₹150\n\n"
        "Final Answer: 150"
    )

    extracted = extract_reasoning_steps(demo_gemini_response)
    structured = structure_reasoning_steps(extracted)

    print("=" * 80)
    print("PHASE 3, OBJECTIVE 20: STRUCTURED MATHEMATICAL STEP REPRESENTATION DEMONSTRATION")
    print("=" * 80)
    print(f"Extraction Status: {structured.status.upper()}")
    print(f"Summary:           {structured.explanation}")
    print(f"Total Expressions: {structured.total_expressions}")
    print(f"Unsupported/NL:    {structured.unsupported_expressions}")
    print(f"Final Answer:      {structured.final_answer} ({structured.final_answer_raw})")
    print("=" * 80)

    for step in structured.steps:
        print(f"\n[STEP {step.step_number}] Header: {step.step_header}")
        print(f"Expressions ({len(step.expressions)}):")
        for i, expr in enumerate(step.expressions, 1):
            print(f"  {i}. Type:   {expr.expression_type}")
            print(f"     Raw:    '{expr.raw_text}'")
            if expr.is_equality:
                print(f"     LHS:    raw='{expr.lhs_raw}', norm={repr(expr.lhs_normalized)}")
                print(f"     RHS:    raw='{expr.rhs_raw}', norm={repr(expr.rhs_normalized)}")
            else:
                print(f"     Norm:   '{expr.rhs_normalized}'")
            print(f"     Valid:  {expr.is_valid_syntax}")
            if expr.label:
                print(f"     Label:  '{expr.label}'")
            if expr.unsupported_reason:
                print(f"     Note:   {expr.unsupported_reason}")
    print("\n" + "=" * 80)
