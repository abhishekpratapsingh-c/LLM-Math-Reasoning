"""
streamlit_app.py
----------------
Phase 5: Interactive Web Application for Hybrid Neuro-Symbolic Mathematical Reasoning.
Objectives 34, 35, 36, and 37:
- Obj 34: Simple, modern interface to enter mathematical questions or select benchmark presets.
- Obj 35: Display LLM-generated step-by-step reasoning trace.
- Obj 36: Display each intermediate step with color-coded verification status badges.
- Obj 37: Highlight incorrect steps, showing SymPy's formal mathematical proof and LLM pedagogical feedback.
- Obj 38: Integrated benchmark results dashboard featuring Phase 4 publication figures.

Usage:
    cd LLM-Math-Reasoning
    streamlit run streamlit_app.py
"""

import os
import sys
import json
import html
import re
import time
import base64
from typing import Dict, Any, Optional, List, Tuple

import streamlit as st
import sympy

# Ensure project root and src/ are in sys.path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
MATH_REASONING_DIR = os.path.join(SRC_DIR, "math_reasoning")

for p in (
    PROJECT_ROOT,
    SRC_DIR,
    MATH_REASONING_DIR,
    os.path.join(MATH_REASONING_DIR, "symbolic"),
    os.path.join(MATH_REASONING_DIR, "detectors"),
    os.path.join(MATH_REASONING_DIR, "pipeline"),
    os.path.join(MATH_REASONING_DIR, "feedback"),
    os.path.join(PROJECT_ROOT, "benchmarks"),
    APP_DIR,
):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

try:
    from math_reasoning.feedback.verification_report import generate_verification_report, VerificationReport
    from math_reasoning.pipeline.step_extractor import extract_reasoning_steps
    from math_reasoning.pipeline.step_structurer import structure_reasoning_steps
    from math_reasoning.pipeline.step_verifier import verify_structured_reasoning
    from math_reasoning.symbolic.step_transition_verifier import verify_step_transitions
    from math_reasoning.detectors.reasoning_error_detector import detect_reasoning_errors
    from math_reasoning.pipeline.deterministic_solver_pipeline import solve_problem
except ImportError:
    from verification_report import generate_verification_report, VerificationReport
    from step_extractor import extract_reasoning_steps
    from step_structurer import structure_reasoning_steps
    from step_verifier import verify_structured_reasoning
    from step_transition_verifier import verify_step_transitions
    from reasoning_error_detector import detect_reasoning_errors
    from deterministic_solver_pipeline import solve_problem

try:
    from math_reasoning.detectors.llm_reasoning import generate_reasoning, clean_llm_reasoning_text
except ImportError:
    try:
        from llm_reasoning import generate_reasoning, clean_llm_reasoning_text
    except ImportError:
        generate_reasoning = None
        clean_llm_reasoning_text = lambda t: t

# Page Configuration
st.set_page_config(
    page_title="Neuro-Symbolic Math Verifier",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling badges, cards, and clean typography
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .badge-verified {
        background-color: #e6f4ea;
        color: #137333;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        border: 1px solid #ceead6;
        display: inline-block;
    }
    .badge-error {
        background-color: #fce8e6;
        color: #c5221f;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        border: 1px solid #fad2cf;
        display: inline-block;
    }
    .badge-warning {
        background-color: #fef7e0;
        color: #b06000;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        border: 1px solid #feefc3;
        display: inline-block;
    }
    .badge-unsupported {
        background-color: #f1f3f4;
        color: #5f6368;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 14px;
        font-size: 0.85rem;
        border: 1px solid #dadce0;
        display: inline-block;
    }
    .step-card {
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 14px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background-color: var(--secondary-background-color, rgba(255, 255, 255, 0.04));
        color: var(--text-color, inherit);
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .step-card-error {
        border-left: 6px solid #d93025;
        background-color: rgba(217, 48, 37, 0.08);
    }
    .step-card-verified {
        border-left: 6px solid #1e8e3e;
        background-color: rgba(30, 142, 62, 0.08);
    }
    .step-card-warning {
        border-left: 6px solid #f9ab00;
        background-color: rgba(249, 171, 0, 0.08);
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 1. Dataset & Benchmark Loader (All 200 Cases)
# ------------------------------------------------------------------------------
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "reasoning_eval_dataset.jsonl")

@st.cache_data
def load_all_benchmark_cases() -> List[Dict[str, Any]]:
    """Loads all 200 curated benchmark evaluation cases from JSONL."""
    if not os.path.exists(DATASET_PATH):
        return []
    cases = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases

ALL_CASES = load_all_benchmark_cases()


# Quick Preset Scenarios for Rapid Demonstrations
PRESET_SAMPLES = {
    "1. Sound Multi-Step Proof (Verified)": {
        "problem": "A bakery sells 4 cakes for $15 each and 6 pies for $10 each. What is the total revenue?",
        "reasoning": (
            "Step 1: Calculate revenue from cakes\n"
            "Revenue from cakes = 4 * 15 = 60\n\n"
            "Step 2: Calculate revenue from pies\n"
            "Revenue from pies = 6 * 10 = 60\n\n"
            "Step 3: Calculate total revenue\n"
            "Total revenue = 60 + 60 = 120\n\n"
            "Final Answer: 120"
        ),
        "notes": "Completely sound arithmetic and algebraic assertions. All steps verified by SymPy."
    },
    "2. Arithmetic Calculation Slip (Rescued Error - eval_092)": {
        "problem": "Find the perimeter of a rectangular garden with length 15 meters and width 7 meters.",
        "reasoning": (
            "Step 1: Add length and width\n"
            "Sum = 15 + 7 = 21\n\n"
            "Step 2: Multiply by 2 for perimeter\n"
            "Perimeter = 2 * 21 = 42\n\n"
            "Final Answer: 42"
        ),
        "notes": "Classic LLM calculation hallucination: 15 + 7 = 21. SymPy catches LHS (22) != RHS (21)."
    },
    "3. Invalid Algebraic Rearrangement (Rescued Error - eval_118)": {
        "problem": "Solve for x: 2*(x + 5) = 3*(x - 1)",
        "reasoning": (
            "Step 1: Expand both sides\n"
            "2*x + 10 = 3*x - 3\n\n"
            "Step 2: Subtract 2x and add 3 to same side\n"
            "x = 7\n\n"
            "Final Answer: 7"
        ),
        "notes": "Invalid algebraic transformation: 2x+10=3x-3 implies x=13, not x=7. Solver detects root mismatch."
    },
    "4. Lost Solution via Division by Variable (eval_131)": {
        "problem": "Find all real solutions to the equation x**2 = 2*x.",
        "reasoning": (
            "Step 1: State initial equation\n"
            "x**2 = 2*x\n\n"
            "Step 2: Divide both sides by x\n"
            "x = 2\n\n"
            "Final Answer: 2"
        ),
        "notes": "Dividing both sides by variable x without condition x != 0 discards the valid root x = 0."
    },
    "5. Division by Zero Operation (eval_081)": {
        "problem": "Evaluate the rational expression (x**2 - 4) / (x - 2) at x = 2.",
        "reasoning": (
            "Step 1: Substitute x = 2 into denominator\n"
            "Denominator = 2 - 2 = 0\n\n"
            "Step 2: Calculate result\n"
            "Result = 0 / 0 = 1\n\n"
            "Final Answer: 1"
        ),
        "notes": "Undefined division by zero detected by symbolic AST validator."
    },
    "6. Conditional Warning: Squaring Both Sides (eval_071)": {
        "problem": "Solve x = 3.",
        "reasoning": (
            "Step 1: Given equation\n"
            "x = 3\n\n"
            "Step 2: Square both sides\n"
            "x**2 = 9\n\n"
            "Final Answer: 3"
        ),
        "notes": "Valid transformation with conditional warning: squaring both sides can introduce extraneous roots."
    },
    "7. Semantic Setup Error (Solver Blind Spot - eval_121)": {
        "problem": "Tom has 3 times as many marbles as Jerry. Together they have 24 marbles. How many does Jerry have?",
        "reasoning": (
            "Step 1: Set up the equation for their total marbles\n"
            "3*x = 24\n\n"
            "Step 2: Solve for x\n"
            "x = 8\n\n"
            "Final Answer: 8"
        ),
        "notes": "The algebra 3x=24 => x=8 is valid, but the problem setup should be x + 3x = 24 (4x = 24). Solver alone misses this; LLM catches it."
    },
}


# ------------------------------------------------------------------------------
# 2. Intelligent Math Reasoning Solver Engine (Online + Offline)
# ------------------------------------------------------------------------------
def parse_relation_expression(e: str, target_sym: str) -> Optional[Tuple[sympy.Expr, str, str]]:
    """Helper to parse a natural language relation into a SymPy expression."""
    e = e.strip().lower()
    word_fracs = {
        "one fourth": (1, 4), "quarter": (1, 4), "one quarter": (1, 4),
        "one third": (1, 3), "half": (1, 2), "one half": (1, 2),
        "two thirds": (2, 3), "three fourths": (3, 4), "three quarters": (3, 4),
        "one fifth": (1, 5)
    }
    for wf, (n, d) in word_fracs.items():
        if re.search(rf"\b{wf}\b", e):
            return sympy.Rational(n, d) * sympy.Symbol(target_sym), f"({n}/{d}) * {target_sym}", f"({n}/{d}) * {{other}}"

    m_frac = re.search(r"(\d+)\s*\/\s*(\d+)(?:th|st|nd|rd)?", e)
    if m_frac:
        n, d = int(m_frac.group(1)), int(m_frac.group(2))
        return sympy.Rational(n, d) * sympy.Symbol(target_sym), f"({n}/{d}) * {target_sym}", f"({n}/{d}) * {{other}}"

    if re.search(r"\b(?:twice|double)\b", e):
        return 2 * sympy.Symbol(target_sym), f"2 * {target_sym}", f"2 * {{other}}"
    if re.search(r"\b(?:thrice|triple)\b", e):
        return 3 * sympy.Symbol(target_sym), f"3 * {target_sym}", f"3 * {{other}}"

    m_times = re.search(r"(\d+(?:\.\d+)?)\s*times", e)
    if m_times:
        factor = sympy.sympify(m_times.group(1))
        return factor * sympy.Symbol(target_sym), f"{factor} * {target_sym}", f"{factor} * {{other}}"

    m_more = re.search(r"(\d+(?:\.\d+)?)\s*more", e)
    if m_more:
        add_val = sympy.sympify(m_more.group(1))
        return sympy.Symbol(target_sym) + add_val, f"{target_sym} + {add_val}", f"{{other}} + {add_val}"

    m_less = re.search(r"(\d+(?:\.\d+)?)\s*less", e)
    if m_less:
        sub_val = sympy.sympify(m_less.group(1))
        return sympy.Symbol(target_sym) - sub_val, f"{target_sym} - {sub_val}", f"{{other}} - {sub_val}"

    return None


def solve_relational_word_problem(text: str) -> Optional[Tuple[str, str]]:
    """
    Parses and solves chained multi-variable relational dependency word problems offline:
    e.g. 'If X is 1/4th of Y and Y is twice of Z and Z is 20, then what is X?'
    """
    cleaned = re.sub(r"^(?:if|given|suppose)\s+", "", text, flags=re.IGNORECASE)
    parts = re.split(r"(?:\b(?:and|then)\b|[,;\.\n]+)", cleaned, flags=re.IGNORECASE)
    clauses = [p.strip() for p in parts if p.strip()]

    target_var = None
    for cl in clauses:
        m_target = re.search(r"(?:what\s+is|find|calculate|evaluate)\s+(?:the\s+value\s+of\s+)?([a-zA-Z])\b", cl, re.IGNORECASE)
        if m_target:
            target_var = m_target.group(1).upper()
            break

    known_values = {}
    relations = {}

    for cl in clauses:
        c = cl.strip().rstrip(",.?")

        # Constant assignment: e.g. 'Z is 20' or 'Z = 20'
        m_const = re.match(r"^([a-zA-Z])\s*(?:is|=|equals)\s*(\d+(?:\.\d+)?)$", c, re.IGNORECASE)
        if m_const:
            var = m_const.group(1).upper()
            val = sympy.sympify(m_const.group(2))
            known_values[var] = val
            continue

        # Relational definition: e.g. 'X is 1/4th of Y', 'Y is twice of Z'
        m_rel = re.match(r"^([a-zA-Z])\s*(?:is|=|equals)\s*(.+?)\s*(?:of|as|than)?\s*([a-zA-Z])$", c, re.IGNORECASE)
        if m_rel:
            v1 = m_rel.group(1).upper()
            rel_str = m_rel.group(2).strip()
            v2 = m_rel.group(3).upper()
            res = parse_relation_expression(rel_str, v2)
            if res:
                sym_expr, form_str, subst_fmt = res
                relations[v1] = (v2, form_str, sym_expr, subst_fmt)
                continue

    if not known_values or not relations:
        return None

    steps = []
    step_num = 1

    # First state the known base values
    for var, val in known_values.items():
        steps.append(f"Step {step_num}: State the given value for {var}\n{var} = {val}")
        step_num += 1

    # Iteratively evaluate the dependency graph
    resolved_any = True
    while relations and resolved_any:
        resolved_any = False
        for v1 in list(relations.keys()):
            v2, form_str, sym_expr, subst_fmt = relations[v1]
            if v2 in known_values:
                val2 = known_values[v2]
                calc_val = sym_expr.subs({sympy.Symbol(v2): val2})
                known_values[v1] = calc_val
                subst_str = subst_fmt.format(other=val2)
                steps.append(f"Step {step_num}: Calculate {v1} from {v2}\n{v1} = {subst_str} = {calc_val}")
                step_num += 1
                del relations[v1]
                resolved_any = True

    final_target = target_var if (target_var and target_var in known_values) else list(known_values.keys())[-1]
    final_ans = known_values[final_target]

    trace = "\n\n".join(steps) + f"\n\nFinal Answer: {final_ans}"
    return trace, f"SymPy Chained Relational Reasoner (Solved {final_target})"


def smart_math_solver(question: str, provider: str = "gemini") -> Tuple[str, str]:
    """
    Dual-mode mathematical reasoning solver:
    - Mode A (Online LLM): When an API key is provided, queries Gemini or Groq
      to generate natural language step-by-step reasoning (Phase 1 & Phase 3).
    - Mode B (Offline Fallback): When running locally without an API key, uses
      SymPy and algebraic patterns so the demo remains interactive.
    Returns: (reasoning_trace, mode_label)
    """
    q_lower = question.lower()
    clean_q = re.sub(r"[\$₹€£]", "", question).strip()
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    has_key = has_gemini if provider == "gemini" else has_groq

    # Attempt Live LLM Reasoning if API key is configured
    if has_key and generate_reasoning:
        try:
            trace = generate_reasoning(question, provider=provider)
            if trace and len(trace.strip()) > 10:
                cleaned_trace = clean_llm_reasoning_text(trace)
                return cleaned_trace.strip(), f"Live LLM ({provider.capitalize()})"
        except Exception:
            pass

    # 1. Chained Relational Dependency Problems (e.g. 'If X is 1/4th of Y and Y is twice of Z and Z is 20, then what is X?')
    rel_res = solve_relational_word_problem(clean_q)
    if rel_res:
        return rel_res

    # 2. Deterministic GSM8K pattern solver pipeline
    pipe_res = solve_problem(clean_q)
    if pipe_res.status == "solved" and pipe_res.constructed_equation and pipe_res.calculated_answer_str:
        eq = pipe_res.constructed_equation
        ans = pipe_res.calculated_answer_str
        trace = (
            f"Step 1: Translate word problem into algebraic equation\n"
            f"{eq}\n\n"
            f"Step 2: Solve for target variable\n"
            f"Answer = {ans}\n\n"
            f"Final Answer: {ans}"
        )
        return trace, "SymPy Pattern Pipeline"

    # 2. Algebraic Equations (Linear, Quadratic, etc. e.g., 'Solve 3*x + 7 = 28' or 'x^2 - 5*x + 6 = 0')
    if "=" in clean_q and any(c.isalpha() for c in clean_q):
        eq_match = re.search(r"([a-zA-Z0-9_\s\+\-\*\/\^\(\)]+)=([a-zA-Z0-9_\s\+\-\*\/\^\(\)]+)", clean_q)
        if eq_match:
            raw_lhs = re.sub(r"^(?:solve|find|evaluate|given|calculate)\s+(?:for\s+[a-zA-Z]\s*[:,-]?\s*)?", "", eq_match.group(1).strip(), flags=re.IGNORECASE)
            raw_rhs = eq_match.group(2).strip()
            sym_lhs = raw_lhs.replace("^", "**")
            sym_rhs = raw_rhs.replace("^", "**")
            try:
                x = sympy.Symbol("x")
                lhs_expr = sympy.sympify(sym_lhs)
                rhs_expr = sympy.sympify(sym_rhs)
                sols = sympy.solve(lhs_expr - rhs_expr, x)
                if sols:
                    if len(sols) == 1:
                        ans_str = str(sols[0])
                    else:
                        ans_str = ", ".join(str(s) for s in sols)
                    trace = (
                        f"Step 1: State the equation to solve\n"
                        f"{raw_lhs} = {raw_rhs}\n\n"
                        f"Step 2: Rearrange terms and solve for x\n"
                        f"x = {ans_str}\n\n"
                        f"Final Answer: {ans_str}"
                    )
                    return trace, "SymPy Equation Solver"
            except Exception:
                pass

    # 3. Pure Arithmetic Expressions with query prefixes (e.g. 'What is 3/4 + 1/2?' or 'Calculate 250 - 45 * 3')
    stripped_expr = re.sub(r"^(?:what\s+is|calculate|evaluate|find(?:\s+the\s+value\s+of)?|compute|simplify)\s+", "", clean_q, flags=re.IGNORECASE).rstrip("?").strip()
    if any(c in stripped_expr for c in "+-*/^") and any(c.isdigit() for c in stripped_expr):
        try:
            val = sympy.sympify(stripped_expr.replace("^", "**"))
            if val.is_number:
                val_str = str(val)
                trace = (
                    f"Step 1: Evaluate arithmetic expression\n"
                    f"{stripped_expr} = {val_str}\n\n"
                    f"Final Answer: {val_str}"
                )
                return trace, "SymPy Arithmetic Engine"
        except Exception:
            pass

    # Extract all numbers and check for domain-specific patterns
    num_matches = re.findall(r"\b\d+(?:\.\d+)?\b", clean_q)
    nums = [float(n) if "." in n else int(n) for n in num_matches]

    # 4. Percentages & Discounts (e.g. '$80 with a 20% discount' or '15% of 200')
    if "%" in question or "percent" in q_lower:
        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", question, flags=re.IGNORECASE)
        if pct_match and len(nums) >= 2:
            pct_val = float(pct_match.group(1))
            base_candidates = [n for n in nums if n != pct_val]
            base_val = base_candidates[0] if base_candidates else pct_val
            pct_amount = base_val * (pct_val / 100.0)
            pct_amount_str = str(int(pct_amount)) if pct_amount.is_integer() else f"{pct_amount:.2f}"
            base_str = str(int(base_val)) if isinstance(base_val, float) and base_val.is_integer() else str(base_val)
            pct_str = str(int(pct_val)) if isinstance(pct_val, float) and pct_val.is_integer() else str(pct_val)
            if any(w in q_lower for w in ["discount", "off", "sale price", "save"]):
                final_val = base_val - pct_amount
                fin_str = str(int(final_val)) if final_val.is_integer() else f"{final_val:.2f}"
                trace = (
                    f"Step 1: Calculate discount amount\n"
                    f"Discount = {base_str} * {pct_str} / 100 = {pct_amount_str}\n\n"
                    f"Step 2: Subtract discount from base price\n"
                    f"Final Price = {base_str} - {pct_amount_str} = {fin_str}\n\n"
                    f"Final Answer: {fin_str}"
                )
                return trace, "SymPy Percentage Reasoner"
            else:
                trace = (
                    f"Step 1: Calculate percentage value\n"
                    f"Result = {base_str} * {pct_str} / 100 = {pct_amount_str}\n\n"
                    f"Final Answer: {pct_amount_str}"
                )
                return trace, "SymPy Percentage Reasoner"

    # 5. Geometry (Perimeter and Area of rectangles/gardens)
    if "perimeter" in q_lower and len(nums) == 2 and any(w in q_lower for w in ["rectangle", "rectangular", "garden", "room", "yard"]):
        l, w = max(nums[0], nums[1]), min(nums[0], nums[1])
        semi = l + w
        peri = 2 * semi
        l_str = str(int(l)) if isinstance(l, float) and l.is_integer() else str(l)
        w_str = str(int(w)) if isinstance(w, float) and w.is_integer() else str(w)
        semi_str = str(int(semi)) if isinstance(semi, float) and semi.is_integer() else str(semi)
        peri_str = str(int(peri)) if isinstance(peri, float) and peri.is_integer() else str(peri)
        trace = (
            f"Step 1: Add length and width\n"
            f"Sum = {l_str} + {w_str} = {semi_str}\n\n"
            f"Step 2: Multiply by 2 for perimeter\n"
            f"Perimeter = 2 * {semi_str} = {peri_str}\n\n"
            f"Final Answer: {peri_str}"
        )
        return trace, "SymPy Geometry Reasoner"

    # 6. Four-number dual-rate word problems (e.g., '4 cakes for 15 each and 6 pies for 10 each')
    if len(nums) == 4 and any(w in q_lower for w in ["total", "revenue", "cost", "sells", "bought", "all"]):
        q1, p1, q2, p2 = nums[0], nums[1], nums[2], nums[3]
        prod1 = q1 * p1
        prod2 = q2 * p2
        tot = prod1 + prod2
        prod1_str = str(int(prod1)) if isinstance(prod1, float) and prod1.is_integer() else str(prod1)
        prod2_str = str(int(prod2)) if isinstance(prod2, float) and prod2.is_integer() else str(prod2)
        tot_str = str(int(tot)) if isinstance(tot, float) and tot.is_integer() else str(tot)
        trace = (
            f"Step 1: Calculate cost of first group\n"
            f"Cost 1 = {q1} * {p1} = {prod1_str}\n\n"
            f"Step 2: Calculate cost of second group\n"
            f"Cost 2 = {q2} * {p2} = {prod2_str}\n\n"
            f"Step 3: Calculate total revenue\n"
            f"Total = {prod1_str} + {prod2_str} = {tot_str}\n\n"
            f"Final Answer: {tot_str}"
        )
        return trace, "SymPy Multi-Rate Reasoner"

    # 7. Three-number word problems (e.g., 'makes 12 and 15, sells for 10 each')
    if len(nums) == 3:
        if any(w in q_lower for w in ["each", "per", "costs", "price"]) and any(w in q_lower for w in ["and", "more", "add", "also"]):
            n1, n2, n3 = nums[0], nums[1], nums[2]
            sum_val = n1 + n2
            tot_val = sum_val * n3
            sum_str = str(int(sum_val)) if isinstance(sum_val, float) and sum_val.is_integer() else str(sum_val)
            tot_str = str(int(tot_val)) if isinstance(tot_val, float) and tot_val.is_integer() else str(tot_val)
            trace = (
                f"Step 1: Calculate total quantity\n"
                f"Total items = {n1} + {n2} = {sum_str}\n\n"
                f"Step 2: Multiply by rate\n"
                f"Total amount = {sum_str} * {n3} = {tot_str}\n\n"
                f"Final Answer: {tot_str}"
            )
            return trace, "SymPy Multi-Step Reasoner"

    # 8. Division / Sharing / Rate / Speed (e.g. 48 students divided into 4 teams, 180 miles in 3 hours)
    if len(nums) == 2 and any(w in q_lower for w in ["divided", "divide", "split", "speed", "miles in", "hours", "per team", "each get", "equally", "share", "shared", "km/h", "mph"]):
        large, small = max(nums[0], nums[1]), min(nums[0], nums[1])
        if small != 0:
            quot = large / small
            quot_str = str(int(quot)) if quot.is_integer() else f"{quot:.2f}"
            large_str = str(int(large)) if isinstance(large, float) and large.is_integer() else str(large)
            small_str = str(int(small)) if isinstance(small, float) and small.is_integer() else str(small)
            trace = (
                f"Step 1: Identify total quantity and divisor\n"
                f"Total = {large_str}\n"
                f"Divisor = {small_str}\n\n"
                f"Step 2: Divide to find amount per unit\n"
                f"Result = {large_str} / {small_str} = {quot_str}\n\n"
                f"Final Answer: {quot_str}"
            )
            return trace, "SymPy Division Reasoner"

    # 9. Two-number word problems (Cost, Rate, Subtraction, Addition)
    if len(nums) == 2:
        n1, n2 = nums[0], nums[1]

        # Subtraction / Remaining
        if any(w in q_lower for w in ["left", "remain", "remaining", "difference", "minus", "sold", "lost", "gave", "subtract", "fewer"]):
            large, small = max(n1, n2), min(n1, n2)
            diff = large - small
            diff_str = str(int(diff)) if isinstance(diff, float) and diff.is_integer() else str(diff)
            large_str = str(int(large)) if isinstance(large, float) and large.is_integer() else str(large)
            small_str = str(int(small)) if isinstance(small, float) and small.is_integer() else str(small)
            trace = (
                f"Step 1: Identify initial amount and amount deducted\n"
                f"Initial quantity = {large_str}\n"
                f"Deducted quantity = {small_str}\n\n"
                f"Step 2: Subtract to calculate remaining amount\n"
                f"Remaining = {large_str} - {small_str} = {diff_str}\n\n"
                f"Final Answer: {diff_str}"
            )
            return trace, "SymPy Arithmetic Reasoner"

        # Rate / Cost / Multiplication
        elif any(w in q_lower for w in ["cost", "costs", "price", "each", "per", "buy", "sells", "how much", "times", "rate", "boxes"]):
            prod = n1 * n2
            prod_str = str(int(prod)) if isinstance(prod, float) and prod.is_integer() else str(prod)
            n1_str = str(int(n1)) if isinstance(n1, float) and n1.is_integer() else str(n1)
            n2_str = str(int(n2)) if isinstance(n2, float) and n2.is_integer() else str(n2)
            trace = (
                f"Step 1: Identify unit rate and quantity\n"
                f"Rate per unit = {n1_str}\n"
                f"Quantity = {n2_str}\n\n"
                f"Step 2: Multiply rate by quantity to calculate total\n"
                f"Total = {n1_str} * {n2_str} = {prod_str}\n\n"
                f"Final Answer: {prod_str}"
            )
            return trace, "SymPy Arithmetic Reasoner"

        # Addition / Sum
        elif any(w in q_lower for w in ["sum", "add", "together", "total", "in all", "both", "more"]):
            s = n1 + n2
            s_str = str(int(s)) if isinstance(s, float) and s.is_integer() else str(s)
            n1_str = str(int(n1)) if isinstance(n1, float) and n1.is_integer() else str(n1)
            n2_str = str(int(n2)) if isinstance(n2, float) and n2.is_integer() else str(n2)
            trace = (
                f"Step 1: Identify given quantities\n"
                f"First amount = {n1_str}\n"
                f"Second amount = {n2_str}\n\n"
                f"Step 2: Add quantities to find total\n"
                f"Total = {n1_str} + {n2_str} = {s_str}\n\n"
                f"Final Answer: {s_str}"
            )
            return trace, "SymPy Arithmetic Reasoner"

    # 10. Guided natural language template when problem requires an LLM
    fallback_trace = (
        "Step 1: Understand problem and identify given values\n"
        "# Define your variables or initial equation here\n\n"
        "Step 2: Perform mathematical calculations\n"
        "# Show your arithmetic or algebraic calculation here\n\n"
        "Final Answer: 0"
    )
    return fallback_trace, "Guided Step Template (Requires LLM for Auto-Solve)"


# ------------------------------------------------------------------------------
# 3. Streamlit Callbacks (100% Compliant with Widget Lifecycle)
# ------------------------------------------------------------------------------
def cb_preset_change():
    """Callback when quick preset changes."""
    preset_name = st.session_state.get("preset_selector")
    if preset_name in PRESET_SAMPLES:
        p_data = PRESET_SAMPLES[preset_name]
        st.session_state["prob_area"] = p_data["problem"]
        st.session_state["trace_area"] = p_data["reasoning"]
        st.session_state["latest_report"] = None
        st.session_state["latest_elapsed"] = None
        st.session_state["last_mode_label"] = "Pre-loaded Benchmark Case"


def cb_library_case_change():
    """Callback when case selected from the full 200-case library."""
    case_idx = st.session_state.get("lib_case_selector")
    if case_idx is not None and 0 <= case_idx < len(ALL_CASES):
        case = ALL_CASES[case_idx]
        st.session_state["prob_area"] = case["problem"]
        st.session_state["trace_area"] = case["reasoning_text"]
        st.session_state["latest_report"] = None
        st.session_state["latest_elapsed"] = None
        st.session_state["last_mode_label"] = f"Benchmark: {case['id']} ({case['ground_truth']['error_category']})"


def cb_auto_generate(provider: str):
    """Callback to solve problem and populate reasoning trace."""
    prob = st.session_state.get("prob_area", "").strip()
    if prob:
        trace, mode = smart_math_solver(prob, provider)
        st.session_state["trace_area"] = trace
        st.session_state["last_mode_label"] = mode
        st.session_state["latest_report"] = None
        st.session_state["latest_elapsed"] = None


def cb_auto_solve_verify(provider: str):
    """Callback to solve problem and immediately verify in one click."""
    prob = st.session_state.get("prob_area", "").strip()
    if prob:
        trace, mode = smart_math_solver(prob, provider)
        st.session_state["trace_area"] = trace
        st.session_state["last_mode_label"] = mode
        t0 = time.time()
        report = generate_verification_report(problem=prob, raw_response=trace)
        st.session_state["latest_report"] = report
        st.session_state["latest_elapsed"] = time.time() - t0


def cb_verify(provider: str = "gemini"):
    """Callback to run verification on existing reasoning steps."""
    prob = st.session_state.get("prob_area", "").strip()
    trace = st.session_state.get("trace_area", "").strip()
    # If problem is provided but reasoning trace is empty, auto-generate first
    if prob and not trace:
        trace, mode = smart_math_solver(prob, provider)
        st.session_state["trace_area"] = trace
        st.session_state["last_mode_label"] = mode

    trace = st.session_state.get("trace_area", "").strip()
    if prob and trace:
        last_mode = st.session_state.get("last_mode_label", "")
        if "Benchmark" not in last_mode and "Preset" not in last_mode:
            trace = clean_llm_reasoning_text(trace)
            st.session_state["trace_area"] = trace
        t0 = time.time()
        report = generate_verification_report(problem=prob, raw_response=trace)
        st.session_state["latest_report"] = report
        st.session_state["latest_elapsed"] = time.time() - t0


def cb_inject_arithmetic_error():
    """Injects a subtle arithmetic slip into Box 2 for live testing."""
    trace = st.session_state.get("trace_area", "")
    # Search for an arithmetic equality like = <number> and modify it
    m = re.search(r"=\s*(\d+)", trace)
    if m:
        orig_val = int(m.group(1))
        new_val = orig_val + 5
        # Replace only the first occurrence
        st.session_state["trace_area"] = trace[:m.start(1)] + str(new_val) + trace[m.end(1):]
        st.session_state["latest_report"] = None


def cb_clear_inputs():
    """Clears both inputs for entering custom problem."""
    st.session_state["prob_area"] = ""
    st.session_state["trace_area"] = ""
    st.session_state["latest_report"] = None
    st.session_state["latest_elapsed"] = None


# ------------------------------------------------------------------------------
# 4. Sidebar Controls & API Configuration
# ------------------------------------------------------------------------------
# Self-contained SVG logo data URI (clean, offline-safe, renders without external network requests)
PYTHON_LOGO_SVG = (
    "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMTAiIGhlaWdodD0iMTEw"
    "IiB2aWV3Qm94PSIwLjIxIC0wLjA3NyAxMTAgMTEwIj48bGluZWFyR3JhZGllbnQgaWQ9ImExIiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVz"
    "ZSIgeDE9IjYzLjgxNTkiIHkxPSI1Ni42ODI5IiB4Mj0iMTE4LjQ5MzQiIHkyPSIxLjgyMjUiIGdyYWRpZW50VHJhbnNmb3JtPSJtYXRyaXgoMSAw"
    "IDAgLTEgLTUzLjI5NzQgNjYuNDMyMSkiPjxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iIzM4N0VCOCIvPjxzdG9wIG9mZnNldD0iMSIgc3Rv"
    "cC1jb2xvcj0iIzM2Njk5NCIvPjwvbGluZWFyR3JhZGllbnQ+PHBhdGggZmlsbD0idXJsKCNhMSkiIGQ9Ik01NS4wMjMtMC4wNzdjLTI1Ljk3MSww"
    "LTI2LjI1LDEwLjA4MS0yNi4yNSwxMi4xNTZjMCwzLjE0OCwwLDEyLjU5NCwwLDEyLjU5NGgyNi43NXYzLjc4MWMwLDAtMjcuODUyLDAtMzcuMzc1"
    "LDBjLTcuOTQ5LDAtMTcuOTM4LDQuODMzLTE3LjkzOCwyNi4yNWMwLDE5LjY3Myw3Ljc5MiwyNy4yODEsMTUuNjU2LDI3LjI4MWMyLjMzNSwwLDku"
    "MzQ0LDAsOS4zNDQsMHMwLTkuNzY1LDAtMTMuMTI1YzAtNS40OTEsMi43MjEtMTUuNjU2LDE1LjQwNi0xNS42NTZjMTUuOTEsMCwxOS45NzEsMCwy"
    "Ni41MzEsMGMzLjkwMiwwLDE0LjkwNi0xLjY5NiwxNC45MDYtMTQuNDA2YzAtMTMuNDUyLDAtMTcuODksMC0yNC4yMTlDODIuMDU0LDExLjQyNiw4"
    "MS41MTUtMC4wNzcsNTUuMDIzLTAuMDc3ek00MC4yNzMsOC4zOTJjMi42NjIsMCw0LjgxMywyLjE1LDQuODEzLDQuODEzYzAsMi42NjEtMi4xNTEs"
    "NC44MTMtNC44MTMsNC44MTNzLTQuODEzLTIuMTUxLTQuODEzLTQuODEzQzM1LjQ2LDEwLjU0MiwzNy42MTEsOC4zOTIsNDAuMjczLDguMzkyeiIv"
    "PjxsaW5lYXJHYWRpZW50IGlkPSJhMiIgZ3JhZGllbnRVbml0cz0idXNlclNwYWNlT25Vc2UiIHgxPSI5Ny4wNDQ0IiB5MT0iMjEuNjMyMSIgeDI9"
    "IjE1NS42NjY1IiB5Mj0iLTM0LjUzMDgiIGdyYWRpZW50VHJhbnNmb3JtPSJtYXRyaXgoMSAwIDAgLTEgLTUzLjI5NzQgNjYuNDMyMSkiPjxzdG9w"
    "IG9mZnNldD0iMCIgc3RvcC1jb2xvcj0iI0ZGRTA1MiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI0ZGQzMzMSIvPjwvbGluZWFyR3Jh"
    "ZGllbnQ+PHBhdGggZmlsbD0idXJsKCNhMikiIGQ9Ik01NS4zOTcsMTA5LjkyM2MyNS45NTksMCwyNi4yODItMTAuMjcxLDI2LjI4Mi0xMi4xNTZj"
    "MC0zLjE0OCwwLTEyLjU5NCwwLTEyLjU5NEg1NC44OTd2LTMuNzgxYzAsMCwyOC4wMzIsMCwzNy4zNzUsMGM4LjAwOSwwLDE3LjkzOC00Ljk1NCwx"
    "Ny45MzgtMjYuMjVjMC0yMy4zMjItMTAuNTM4LTI3LjI4MS0xNS42NTYtMjcuMjgxYy0yLjMzNiwwLTkuMzQ0LDAtOS4zNDQsMHMwLDEwLjIxNiww"
    "LDEzLjEyNWMwLDUuNDkxLTIuNjMxLDE1LjY1Ni0xNS40MDYsMTUuNjU2Yy0xNS45MSwwLTE5LjQ3NiwwLTI2LjUzMiwwYy0zLjg5MiwwLTE0Ljkw"
    "NiwxLjg5Ni0xNC45MDYsMTQuNDA2YzAsMTQuNDc1LDAsMTguMjY1LDAsMjQuMjE5QzI4LjM2NiwxMDAuNDk3LDMxLjU2MiwxMDkuOTIzLDU1LjM5"
    "NywxMDkuOTIzeiBNNzAuMTQ4LDEwMS40NTRjLTIuNjYyLDAtNC44MTMtMi4xNTEtNC44MTMtNC44MTNzMi4xNS00LjgxMyw0LjgxMy00LjgxM2My"
    "LjY2MSwwLDQuODEzLDIuMTUxLDQuODEzLDQuODEzUzcyLjgwOSwxMDEuNDU0LDcwLjE0OCwxMDEuNDU0eiIvPjwvc3ZnPg=="
)

def render_sidebar():

    # Decode Base64 SVG into actual SVG markup
    logo_svg = base64.b64decode(
        PYTHON_LOGO_SVG.split(",", 1)[1]
    ).decode("utf-8")

    # Render SVG directly
    st.sidebar.markdown(
        f"""
        <div style="margin-bottom: 20px; width: 46px; height: 46px;">
            {logo_svg}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.title("Problem Explorer & Config")

    mode = st.sidebar.radio(
        "Choose Mode:",
        ["Featured Presets", "Browse All 200 Benchmark Cases", "Custom Math Problem"],
        index=0
    )

    if mode == "Featured Presets":
        if "preset_selector" not in st.session_state:
            st.session_state["preset_selector"] = list(PRESET_SAMPLES.keys())[0]

        st.sidebar.selectbox(
            "Select Scenario Preset:",
            list(PRESET_SAMPLES.keys()),
            key="preset_selector",
            on_change=cb_preset_change,
        )

    elif mode == "Browse All 200 Benchmark Cases":
        st.sidebar.markdown("**Filter Canonical Benchmark (N=200):**")
        cat_filter = st.sidebar.selectbox(
            "Filter by Error Taxonomy:",
            [
                "All Categories (200 cases)",
                "none (Sound Proofs - 60 cases)",
                "arithmetic_error (26 cases)",
                "invalid_transformation (29 cases)",
                "lost_solution (16 cases)",
                "division_by_zero (15 cases)",
                "domain_violation (17 cases)",
                "incorrect_setup (17 cases)",
                "conditional_warning (10 cases)",
                "unsupported (10 cases)",
            ]
        )

        filter_key = cat_filter.split(" ")[0]
        if filter_key == "All":
            filtered_cases = ALL_CASES
        else:
            filtered_cases = [c for c in ALL_CASES if c["ground_truth"]["error_category"] == filter_key]

        case_options = {
            idx: f"[{c['id']}] {c['problem'][:45]}... ({c['ground_truth']['error_category']})"
            for idx, c in enumerate(filtered_cases)
        }

        selected_case_idx = st.sidebar.selectbox(
            "Select Benchmark Case:",
            options=list(case_options.keys()),
            format_func=lambda x: case_options[x],
            key="lib_case_selector",
            on_change=cb_library_case_change,
        )

    elif mode == "Custom Math Problem":
        st.sidebar.markdown("**Custom Problem Mode**")
        st.sidebar.caption("Type your mathematical problem or equation in Box 1. Click 'Auto-Solve & Verify' to generate step-by-step reasoning and run SymPy proofs.")
        st.sidebar.button(
            "Clear Fields for New Problem",
            on_click=cb_clear_inputs,
            use_container_width=True
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("LLM Provider Settings")

    provider_choice = st.sidebar.selectbox(
        "Tutor LLM Provider:",
        ["gemini", "groq"],
        index=0
    )

    user_api_key = st.sidebar.text_input(
        f"{provider_choice.capitalize()} API Key (Optional):",
        type="password",
        value=os.getenv("GEMINI_API_KEY" if provider_choice == "gemini" else "GROQ_API_KEY", ""),
        help="Paste your free Gemini or Groq API key to enable live AI reasoning and tutoring."
    )
    if user_api_key:
        if provider_choice == "gemini":
            os.environ["GEMINI_API_KEY"] = user_api_key.strip()
        else:
            os.environ["GROQ_API_KEY"] = user_api_key.strip()

    has_active_key = bool(os.getenv("GEMINI_API_KEY") if provider_choice == "gemini" else os.getenv("GROQ_API_KEY"))
    status_str = "🟢 Live AI Active" if has_active_key else "⚪ Offline SymPy Engine Active"
    st.sidebar.caption(f"Reasoning Engine: **{status_str}**")

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Hybrid Neuro-Symbolic Pipeline**\n"
        "• Semantic Extraction (LLM)\n"
        "• Formal AST Equivalence (SymPy)\n"
        "• Domain & Zero-Division Proofs\n"
        "• Pedagogical Explanations"
    )

    return provider_choice


# ------------------------------------------------------------------------------
# 5. Main Application UI & Tabs
# ------------------------------------------------------------------------------
def main():
    provider_choice = render_sidebar()

    st.markdown('<h2 class="main-title">📐 Neuro-Symbolic Mathematical Reasoning Verifier</h2>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Automated step-by-step mathematical reasoning verification combining SymPy formal proofs and LLM semantic understanding.</div>', unsafe_allow_html=True)

    tab_verify, tab_benchmarks, tab_about = st.tabs([
        "Step-by-Step Verification",
        "Benchmark & Experimental Results",
        "System Architecture & Theory"
    ])

    with tab_verify:
        # Initialize text areas if first load
        if "prob_area" not in st.session_state:
            st.session_state["prob_area"] = PRESET_SAMPLES[list(PRESET_SAMPLES.keys())[0]]["problem"]
        if "trace_area" not in st.session_state:
            st.session_state["trace_area"] = PRESET_SAMPLES[list(PRESET_SAMPLES.keys())[0]]["reasoning"]

        col_input, col_trace = st.columns([1, 1])

        with col_input:
            st.subheader("1. Problem Statement")
            st.text_area(
                "Math Problem Prompt:",
                height=130,
                placeholder="Enter mathematical word problem or equation (e.g. 'An apple costs $10 so how much does 20 apples cost?')...",
                key="prob_area",
            )

            btn_gen_col1, btn_gen_col2 = st.columns([1.3, 1])
            with btn_gen_col1:
                st.button(
                    "Auto-Generate Solution Steps",
                    on_click=cb_auto_generate,
                    args=(provider_choice,),
                    use_container_width=True,
                    help="Solves the problem using live LLM or SymPy and populates Box 2."
                )
            with btn_gen_col2:
                st.button(
                    "Clear Prompt",
                    on_click=cb_clear_inputs,
                    use_container_width=True
                )

        with col_trace:
            st.subheader("2. Solution Reasoning Trace")
            st.text_area(
                "Multi-Step Reasoning (with Step N headers):",
                height=200,
                placeholder="Step 1: ...\nStep 2: ...\nFinal Answer: ...",
                key="trace_area",
            )

            if st.session_state.get("last_mode_label"):
                st.caption(f"⚡ *Solver Source*: `{st.session_state['last_mode_label']}`")

        # Primary Action Buttons
        st.markdown("---")
        btn_col1, btn_col2, btn_col3 = st.columns([1.5, 1.2, 1])
        with btn_col1:
            st.button(
                "Auto-Solve & Verify",
                on_click=cb_auto_solve_verify,
                args=(provider_choice,),
                type="primary",
                use_container_width=True,
                help="Automatically solves the problem in Box 1 and runs formal verification."
            )
        with btn_col2:
            st.button(
                "Verify Reasoning Steps",
                on_click=cb_verify,
                args=(provider_choice,),
                use_container_width=True,
                help="Runs symbolic AST verification on whatever steps are currently in Box 2."
            )
        with btn_col3:
            st.button(
                "Inject Error Demo",
                on_click=cb_inject_arithmetic_error,
                use_container_width=True,
                help="Injects a deliberate arithmetic slip into Box 2 to see SymPy catch it!"
            )

        # Render Verification Results if available
        if st.session_state.get("latest_report") is not None:
            report: VerificationReport = st.session_state["latest_report"]
            elapsed = st.session_state.get("latest_elapsed", 0.0)
            reasoning_text = st.session_state.get("trace_area", "")

            st.markdown("---")
            st.subheader("3. Verification Summary & Step Breakdown")

            # Metric Cards
            m1, m2, m3, m4, m5 = st.columns(5)

            status_map = {
                "verified": ("🟢 Verified", "Sound Proof"),
                "errors_detected": ("🔴 Errors Detected", "Flawed Reasoning"),
                "warnings": ("🟡 Warnings", "Potential Extraneous Roots"),
                "partially_verified": ("⚪ Partially Verified", "Unsupported Equations"),
            }
            status_display, status_desc = status_map.get(report.summary.overall_status, (report.summary.overall_status, ""))

            m1.metric("Overall Status", status_display, help=status_desc)
            m2.metric("Total Steps", report.summary.total_steps)
            m3.metric("Definite Errors", report.summary.total_detected_errors)
            m4.metric("Warnings", report.summary.total_warnings)
            m5.metric("Latency", f"{elapsed:.2f}s")

            # Intermediate Step Cards
            st.markdown("#### Intermediate Steps Audit")

            extracted = extract_reasoning_steps(reasoning_text)
            structured = structure_reasoning_steps(extracted)
            verified = verify_structured_reasoning(structured)
            transitions = verify_step_transitions(structured, verified)
            errors = detect_reasoning_errors(structured, verified, transitions)

            # Map errors and warnings by step
            error_steps = set(errors.flagged_error_steps)
            warning_steps = set(errors.flagged_warning_steps)
            unsupported_steps = {s.step_number for s in errors.step_reports if s.has_unsupported}

            for step in structured.steps:
                step_num = step.step_number
                is_err = step_num in error_steps
                is_warn = step_num in warning_steps
                is_unsupp = step_num in unsupported_steps

                if is_err:
                    card_class = "step-card step-card-error"
                    badge_html = '<span class="badge-error">🔴 Mathematical Error</span>'
                elif is_warn:
                    card_class = "step-card step-card-warning"
                    badge_html = '<span class="badge-warning">🟡 Conditional Warning</span>'
                elif is_unsupp:
                    card_class = "step-card"
                    badge_html = '<span class="badge-unsupported">⚪ Unsupported Formula</span>'
                else:
                    card_class = "step-card step-card-verified"
                    badge_html = '<span class="badge-verified">🟢 Verified Sound</span>'

                # Find specific issues for this step
                step_issues = [
                    issue for s_rep in errors.step_reports if s_rep.step_number == step_num
                    for issue in s_rep.issues
                ]

                display_step_text = html.escape(clean_llm_reasoning_text(step.original_text.strip())).replace("\n", "<br>")

                st.markdown(f"""
                <div class="{card_class}">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <h4 style="margin:0; font-size:1.1rem; color:inherit;">Step {step_num}</h4>
                        {badge_html}
                    </div>
                    <p style="margin:0; font-size:1.0rem; color:inherit; opacity:0.92; line-height:1.5;">{display_step_text}</p>
                </div>
                """, unsafe_allow_html=True)

                if step_issues:
                    for issue in step_issues:
                        if issue.is_definite_error:
                            st.error(f"**Error Category**: `{issue.error_category}`\n\n**SymPy Mathematical Evidence**: {issue.explanation}")
                        elif issue.verification_status == "warning":
                            st.warning(f"**Warning Category**: `{issue.error_category}`\n\n**Mathematical Caveat**: {issue.explanation}")
                        elif issue.verification_status == "unsupported":
                            st.info(f"**Semantic Notice**: `{issue.error_category}` — {issue.explanation}")

                        if issue.conditions:
                            st.caption(f"Active Domain Constraints: `{', '.join(issue.conditions)}`")

            # Final Answer Section
            if report.problem_info.final_answer:
                st.info(f"**Final Answer Stated in Solution**: `{report.problem_info.final_answer}`")

            # Exportable Markdown Report
            with st.expander("📄 View Full Markdown Verification Report"):
                st.code(report.to_markdown(), language="markdown")

    with tab_benchmarks:
        st.subheader("Phase 4 Comparative Evaluation Results (187 Common Benchmark Cases)")
        st.markdown(
            "Empirical evaluation comparing Four Paradigms across the canonical 200-case dataset "
            "(`data/reasoning_eval_dataset.jsonl`) and the 187 common cases audited in Phase 4."
        )

        charts_dir = os.path.join(PROJECT_ROOT, "results", "charts")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.image(os.path.join(charts_dir, "01_four_system_performance_comparison.png"), caption="Fig 1: Cross-System Performance Metrics", use_container_width=True)
            st.image(os.path.join(charts_dir, "03_confusion_matrices_grid.png"), caption="Fig 3: Confusion Matrices Across Systems", use_container_width=True)
        with col_b2:
            st.image(os.path.join(charts_dir, "02_error_category_recall_breakdown.png"), caption="Fig 2: Recall Breakdown by Mathematical Error Class", use_container_width=True)
            st.image(os.path.join(charts_dir, "04_hybrid_error_contribution_breakdown.png"), caption="Fig 4: Neuro-Symbolic Error Contribution Analysis", use_container_width=True)

        st.markdown("### Common 187-Case Performance Matrix")
        summary_df = {
            "System / Paradigm": ["Obj 27: LLM Baseline", "Obj 28: Improved LLM", "Obj 29: Solver-Only", "Obj 30: Hybrid System"],
            "Architecture": ["Zero-Shot Direct Prompt", "9-Stage Taxonomy Prompt", "SymPy AST Verifier", "Asymmetric Fusion Kernel"],
            "Strict Acc": ["96.79%", "96.79%", "66.31%", "95.72%"],
            "Precision": ["97.20%", "97.20%", "90.62%", "93.04%"],
            "Recall": ["97.20%", "97.20%", "54.21%", "100.00%"],
            "F1-Score": ["97.20%", "97.20%", "67.84%", "96.40%"],
            "Step Loc Acc": ["97.12%", "96.15%", "84.48%", "97.20%"],
            "False Negatives": ["3", "3", "49", "0"],
        }
        st.dataframe(summary_df, use_container_width=True)

    with tab_about:
        st.subheader("System Architecture & Theoretical Principles")
        st.markdown("""
        ### Why Hybrid Neuro-Symbolic Verification?

        | Capability | Pure LLMs | Pure Symbolic Solvers | Hybrid System (Ours) |
        | :--- | :---: | :---: | :---: |
        | **Natural Language Understanding** | ✅ Superior | ❌ None (0% on Setup) | ✅ Superior |
        | **Arithmetic Precision** | ❌ Hallucination Risk | ✅ 100% Exact Proof | ✅ 100% Exact Proof |
        | **Step Transition Validation** | ⚠️ Attention Drift | ✅ Formal AST Equivalence | ✅ Formal AST Equivalence |
        | **Domain & Boundary Enforcement** | ⚠️ Soft Compliance | ✅ Hard AST Restrictions | ✅ Hard AST Restrictions |
        | **Overall Error Recall** | 97.20% | 54.21% | **100.00%** |

        ### Asymmetric Evidence Fusion Strategy
        1. **Symbolic Proof Priority**: When the deterministic solver identifies an arithmetic discrepancy, invalid algebraic transformation, or division by zero, its formal mathematical proof overrides LLM acceptance.
        2. **Semantic Setup Priority**: When internal equations follow algebraically from each other but mismodel the natural language word problem, the LLM catches the initial setup error where the solver has 0% coverage.
        3. **Immutability of Mathematical Evidence**: Symbolic solver evidence is frozen and immutable; downstream LLMs are only permitted to explain the finding as pedagogical tutors.
        """)


if __name__ == "__main__":
    main()
