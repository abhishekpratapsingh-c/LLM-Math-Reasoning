"""
llm_reasoning.py
----------------
Phase 3: Automatic Error Detection in LLM Reasoning.
Objective 18: LLM Mathematical Problem Solver.

Accepts mathematical problems and generates step-by-step reasoning using
existing LLM providers (Gemini free-tier, Groq).
Returns the complete raw textual reasoning response without parsing or filtering.
Zero paid APIs. Completely modular.
"""

import os
import re
import sys
from typing import Optional, Any

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import get_llm_client, call_llm


REASONING_PROMPT_TEMPLATE = (
    "Solve the following mathematical problem step by step.\n\n"
    "Requirements:\n"
    "1. Show your complete mathematical reasoning.\n"
    "2. Present your work as clearly numbered steps (e.g., Step 1:, Step 2:, ...).\n"
    "3. State your equations and calculations explicitly in each step using clean plain-text math "
    "(e.g., Initial = 10, Given = 1/2 * 2 = 1, Total = 0 + 1 = 1, 2*x + 4 = 24) without Markdown bolding (**), "
    "LaTeX delimiters (\\[, \\], \\(, \\), $), or LaTeX macros.\n"
    "4. Do NOT write word-only or multi-variable formula intermediates before numbers "
    "(avoid 'Given = Fraction * Initial = 1/2 * 2 = 1'; write directly 'Given = 1/2 * 2 = 1').\n"
    "5. Clearly identify the final numerical answer at the end in the format: 'Final Answer: <value>'.\n\n"
    "Problem:\n"
    "{problem}"
)

SUPPORTED_PROVIDERS = ("gemini", "groq")


def _convert_word_only_formula_line(ln: str) -> str:
    """
    If a line is a pure multi-word conceptual formula containing '=' with zero digits
    (e.g. 'Remaining apples = initial apples - apples given away'), rewrites the '='
    to 'is' so it reads naturally as prose and does not trigger an 'unsupported
    natural_language_formula' abstention when verifying live LLM solutions.
    Preserves algebraic equations with single-letter variables (e.g. 'y = m * x + b', 'A = B + C').
    """
    if "=" not in ln:
        return ln
    # Preserve Step header lines unless they have an inline word-formula
    step_prefix = ""
    rest = ln
    m_step = re.match(r"^(Step\s+\d+\s*[:.)-]?\s*)", ln, flags=re.IGNORECASE)
    if m_step:
        step_prefix = m_step.group(1)
        rest = ln[m_step.end():]
    if "=" not in rest or rest.count("=") > 1 or re.search(r"\d", rest):
        return ln
    lhs, rhs = rest.split("=", 1)
    # Count multi-letter English words (2+ chars) on both sides
    words_lhs = re.findall(r"\b[a-zA-Z]{2,}\b", lhs)
    words_rhs = re.findall(r"\b[a-zA-Z]{2,}\b", rhs)
    if (len(words_lhs) >= 1 and len(words_rhs) >= 2) or (len(words_lhs) >= 2 and len(words_rhs) >= 1):
        return f"{step_prefix}{lhs.strip()} is calculated as {rhs.strip()}"
    return ln


def clean_llm_reasoning_text(text: str) -> str:
    """
    Cleans raw LLM reasoning text into crisp, readable plain-text math suitable
    for UI display and symbolic AST verification.
    Removes Markdown bold/heading markers (**, __, ###), LaTeX math delimiters
    (\\[, \\], \\(, \\), $$, $), and converts LaTeX math macros (\\frac, \\text,
    \\Longrightarrow, \\times, \\div, \\displaystyle, \\quad) into clean ASCII notation,
    while preserving Python exponentiation '**' between numbers/variables.
    """
    if not text or not isinstance(text, str):
        return ""

    s = text

    # 1. Convert escaped dollar \$ -> $ before stripping inline math $...$
    s = s.replace(r"\$", "\uFFF0")

    # 2. Convert display math blocks \[ ... \] to clean indented/newline equations
    def _replace_display_block(m: re.Match) -> str:
        inner = " ".join(line.strip() for line in m.group(1).splitlines() if line.strip())
        return f"\n{inner}\n"

    s = re.sub(r"\\\[([\s\S]*?)\\\]", _replace_display_block, s)
    s = re.sub(r"\$\$([\s\S]*?)\$\$", _replace_display_block, s)

    # 3. Remove remaining LaTeX inline delimiters \( \) and \[ \]
    s = re.sub(r"\\+\[|\\+\]|\\+\(|\\+\)", "", s)
    # Strip inline $...$ wrappers (currency $ was protected as \uFFF0)
    s = re.sub(r"\$([^$\n]+)\$", r"\1", s)
    s = s.replace("\uFFF0", "$")

    # 4. Unwrap \boxed{...}, \text{...}, \mathrm{...}, \mathbf{...}
    for _ in range(3):
        s = re.sub(r"\\+boxed\s*\{([^{}]+)\}", r"\1", s)
        s = re.sub(r"\\+(?:text|mathrm|mathbf|textbf|textit|mbox)\s*\{([^{}]+)\}", r"\1", s)

    # 5. Convert \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} -> (a)/(b) or a/b
    def _fmt_frac(m: re.Match) -> str:
        num = m.group(1).strip()
        den = m.group(2).strip()
        num_s = num if re.match(r"^[a-zA-Z0-9_.]+$", num) else f"({num})"
        den_s = den if re.match(r"^[a-zA-Z0-9_.]+$", den) else f"({den})"
        return f"{num_s}/{den_s}"

    frac_pat = re.compile(r"\\+[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    for _ in range(3):
        s = frac_pat.sub(_fmt_frac, s)

    # 6. Convert \sqrt{a} -> sqrt(a) / (a)**(1/2)
    s = re.sub(r"\\+sqrt\s*\{([^{}]+)\}", r"(\1)^(1/2)", s)

    # 7. Convert braced exponents and subscripts: x^{2} -> x^2, Cost_{1} -> Cost_1
    s = re.sub(r"\^\s*\{([^{}]+)\}", lambda m: f"^{m.group(1)}" if len(m.group(1).strip()) == 1 else f"^({m.group(1).strip()})", s)
    s = re.sub(r"_\s*\{([^{}]+)\}", r"_\1", s)

    # 8. Convert LaTeX arrows and operators to clean plain-text equivalents
    s = re.sub(
        r"(?:\\+(?:quad|qquad|,|;|\s)*)?\\+(?:Longleftrightarrow|Leftrightarrow|iff)\b(?:\\+(?:quad|qquad|,|;|\s)*)?",
        " <=> ",
        s,
    )
    s = re.sub(
        r"(?:\\+(?:quad|qquad|,|;|\s)*)?\\+(?:Longrightarrow|Rightarrow|implies|longrightarrow|rightarrow|mapsto|to)\b(?:\\+(?:quad|qquad|,|;|\s)*)?",
        " => ",
        s,
    )
    s = re.sub(r"\\+(?:times|cdot|ast)\b", " * ", s)
    s = re.sub(r"\\+div\b", " / ", s)
    s = re.sub(r"\\+le(?:q)?\b", "<=", s)
    s = re.sub(r"\\+ge(?:q)?\b", ">=", s)
    s = re.sub(r"\\+ne(?:q)?\b", "!=", s)
    # Normalize unicode minus/dash characters (−, –, —, ‐, ‑, ‒) to ASCII '-'
    for dash_ch in ("\u2212", "\u2013", "\u2014", "\u2010", "\u2011", "\u2012", "\ufe63", "\uff0d"):
        s = s.replace(dash_ch, "-")

    # 9. Remove purely cosmetic LaTeX macros (\displaystyle, \left, \right, \quad, \qquad, \, \; \!)
    s = re.sub(r"\\+(?:displaystyle|textstyle|scriptstyle|left|right|quad|qquad)\b", " ", s)
    s = re.sub(r"\\+[,;!:]", " ", s)

    # 10. Clean Markdown formatting (**bold**, __bold__, ### headers, leading '- ' bullets)
    # Protect Python exponentiation '**' strictly on the same line (no newlines inside horizontal whitespace)
    s = re.sub(r"(?<=[a-zA-Z0-9_)])[ \t]*\*\*[ \t]*(?=[+-]?[ \t]*(?:[0-9(]|\b[a-zA-Z_]\w*\b(?!\s+\d+:)))", "\uFFF1", s)
    s = s.replace("**", "").replace("__", "")
    s = s.replace("\uFFF1", "**")
    s = s.replace("`", "")

    # Process line-by-line to strip markdown headings, list bullets, and collapse noisy whitespace
    cleaned_lines = []
    for raw_line in s.splitlines():
        ln = raw_line.strip()
        if not ln:
            cleaned_lines.append("")
            continue
        # Strip leading markdown header hashes (e.g. '### Step 1:')
        ln = re.sub(r"^#{1,6}\s+", "", ln)
        # Strip leading markdown list bullet ('- ', '* ', '• ') when not a negative number (e.g. '-10')
        ln = re.sub(r"^(?:[\*\•]\s+|\-\s+(?![\d.]))", "", ln)
        # Clean stray space before sentence-ending period (e.g. 'Initial apples of X = 10 .')
        ln = re.sub(r"\s+\.$", ".", ln)
        # Collapse multiple horizontal spaces
        ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        # Rewrite pure multi-word conceptual '=' formulas (no numbers) into clean prose
        ln = _convert_word_only_formula_line(ln)
        cleaned_lines.append(ln)

    # Collapse consecutive blank lines, and remove blank line immediately following a 'Step N:' header line
    out = "\n".join(cleaned_lines)
    out = re.sub(r"(?m)^(Step\s+\d+[^\n]*)\n\n+", r"\1\n", out, flags=re.IGNORECASE)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def generate_reasoning(
    problem: str,
    provider: str = "gemini",
    client: Optional[Any] = None,
    model_name: Optional[str] = None,
) -> str:
    """
    Submits a mathematical problem to the specified LLM provider and retrieves
    its complete step-by-step reasoning.

    Parameters
    ----------
    problem : str
        The mathematical word problem or question to solve.
    provider : str, default 'gemini'
        The LLM provider to query ('gemini' or 'groq').
    client : Any, optional
        An optional pre-initialized LLM client instance (for testing/dependency injection).
    model_name : str, optional
        An optional model override (for testing/dependency injection).

    Returns
    -------
    str
        The complete, unparsed, raw textual response generated by the LLM.

    Raises
    ------
    ValueError
        If the problem string is empty, whitespace, or invalid, or if the provider is unsupported.
    RuntimeError
        If an API error, rate limit, or network failure occurs during client initialization or inference.
    """
    # 1. Validate problem input
    if problem is None or not isinstance(problem, str) or not problem.strip():
        raise ValueError("Problem input cannot be empty, whitespace, or non-string.")

    # 2. Validate provider selection
    if not isinstance(provider, str) or provider.strip().lower() not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Supported providers: {list(SUPPORTED_PROVIDERS)}."
        )

    provider_norm = provider.strip().lower()
    cleaned_problem = problem.strip()
    prompt = REASONING_PROMPT_TEMPLATE.format(problem=cleaned_problem)

    # 3. Initialize client if not injected
    if client is None or model_name is None:
        try:
            init_client, init_model = get_llm_client(provider_norm)
            active_client = client if client is not None else init_client
            active_model = model_name if model_name is not None else init_model
        except ValueError:
            # Propagate configuration errors (e.g. missing API keys or invalid provider)
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to initialize client for provider '{provider_norm}': {e}") from e
    else:
        active_client = client
        active_model = model_name

    # 4. Execute LLM inference with graceful error handling
    try:
        raw_response = call_llm(active_client, provider_norm, active_model, prompt)
        if raw_response is None or not str(raw_response).strip():
            raise RuntimeError(
                f"LLM provider '{provider_norm}' (model '{active_model}') returned an empty response."
            )
        return str(raw_response)
    except RuntimeError:
        # Propagate handled runtime errors (e.g. rate limit quota exhaustion from call_llm)
        raise
    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "rate_limit" in err_str.lower():
            raise RuntimeError(
                f"Rate limit exceeded while querying '{provider_norm}' ({active_model}): {e}"
            ) from e
        raise RuntimeError(
            f"Inference error with LLM provider '{provider_norm}' ({active_model}): {e}"
        ) from e


if __name__ == "__main__":
    demo_problem = (
        "A shopkeeper buys 3 notebooks for ₹40 each and 2 pens for ₹15 each. What is the total cost?"
    )
    problem_to_solve = sys.argv[1] if len(sys.argv) > 1 else demo_problem
    provider_to_use = sys.argv[2] if len(sys.argv) > 2 else "gemini"

    print("=" * 75)
    print("PHASE 3, OBJECTIVE 18: LLM MATHEMATICAL REASONING DEMONSTRATION")
    print("=" * 75)
    print(f"Problem:  {problem_to_solve}")
    print(f"Provider: {provider_to_use}")
    print("-" * 75)
    print("Querying LLM for step-by-step mathematical reasoning...\n")

    try:
        reasoning_output = generate_reasoning(problem_to_solve, provider=provider_to_use)
        print("Complete Raw Reasoning Response:")
        print("-" * 75)
        print(reasoning_output)
        print("-" * 75)
        print("\nDemonstration completed successfully.")
    except Exception as err:
        print(f"Error during reasoning generation: {err}")
        sys.exit(1)
