"""
test_streamlit_app.py
---------------------
Test suite verifying that streamlit_app.py compiles cleanly, its presets run without errors,
and all static assets and benchmark charts exist and load properly.
"""

import os
import sys
import unittest

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from streamlit_app import PRESET_SAMPLES, smart_math_solver
from verification_report import generate_verification_report, VerificationReport


class TestStreamlitApp(unittest.TestCase):

    def test_charts_exist(self):
        """Verify that all 4 generated Phase 4 figures exist on disk and are non-empty."""
        expected_charts = [
            "01_four_system_performance_comparison.png",
            "02_error_category_recall_breakdown.png",
            "03_confusion_matrices_grid.png",
            "04_hybrid_error_contribution_breakdown.png",
        ]
        project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        charts_dir = os.path.join(project_root, "results", "charts")
        for c in expected_charts:
            p = os.path.join(charts_dir, c)
            self.assertTrue(os.path.exists(p), f"Missing chart file: {p}")
            self.assertGreater(os.path.getsize(p), 1000, f"Chart file is too small or empty: {p}")

    def test_smart_math_solver_custom_word_problems(self):
        """Verify smart_math_solver correctly handles custom word problems and equations offline."""
        test_cases = [
            ("An apple costs $10 so how much does 20 apples cost?", "200"),
            ("Solve 2*x + 5 = 15", "5"),
            ("There are 48 students divided equally into 4 teams. How many students per team?", "12"),
            ("Bob has 15 apples and gives 7 to Alice. How many does he have left?", "8"),
            ("A car travels 180 miles in 3 hours. What is its speed?", "60"),
            ("A jacket costs $80 with a 20% discount. What is the sale price?", "64"),
            ("What is 3/4 + 1/2?", "5/4"),
            ("Find the perimeter of a rectangular garden with length 15 and width 7.", "44"),
            ("If X is 1/4th of Y and Y is twice of Z and Z is 20, then what is X?", "10"),
            ("If A is 3 times B and B is 5 more than C and C is 10, what is A?", "45"),
        ]
        for query, expected_ans in test_cases:
            trace, mode = smart_math_solver(query)
            self.assertIn(f"Final Answer: {expected_ans}", trace, f"Failed on query: {query}")
            rep = generate_verification_report(problem=query, raw_response=trace)
            self.assertEqual(rep.summary.overall_status, "verified", f"Verification failed on: {query}")
            self.assertEqual(rep.summary.total_detected_errors, 0)

    def test_preset_1_sound_proof(self):
        """Preset 1: Sound proof should return verified status with 0 definite errors."""
        p = PRESET_SAMPLES["1. Sound Multi-Step Proof (Verified)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "verified")
        self.assertEqual(rep.summary.total_detected_errors, 0)

    def test_preset_2_arithmetic_slip(self):
        """Preset 2: Arithmetic error (15 + 7 = 21) should be flagged as errors_detected."""
        p = PRESET_SAMPLES["2. Arithmetic Calculation Slip (Rescued Error - eval_092)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "errors_detected")
        self.assertGreaterEqual(rep.summary.total_detected_errors, 1)

    def test_preset_3_invalid_rearrangement(self):
        """Preset 3: Invalid algebraic rearrangement (2x+10 = 3x-3 => x=7) should be flagged."""
        p = PRESET_SAMPLES["3. Invalid Algebraic Rearrangement (Rescued Error - eval_118)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "errors_detected")
        self.assertGreaterEqual(rep.summary.total_detected_errors, 1)

    def test_preset_4_lost_solution(self):
        """Preset 4: Lost solution via division by variable (x^2 = 2x => x=2) should be flagged."""
        p = PRESET_SAMPLES["4. Lost Solution via Division by Variable (eval_131)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "errors_detected")
        self.assertGreaterEqual(rep.summary.total_detected_errors, 1)

    def test_preset_5_division_by_zero(self):
        """Preset 5: Division by zero should be flagged."""
        p = PRESET_SAMPLES["5. Division by Zero Operation (eval_081)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "errors_detected")
        self.assertGreaterEqual(rep.summary.total_detected_errors, 1)

    def test_preset_6_conditional_warning(self):
        """Preset 6: Squaring both sides should produce warnings, not definite error."""
        p = PRESET_SAMPLES["6. Conditional Warning: Squaring Both Sides (eval_071)"]
        rep = generate_verification_report(p["problem"], p["reasoning"])
        self.assertEqual(rep.summary.overall_status, "warnings")
        self.assertEqual(rep.summary.total_detected_errors, 0)
        self.assertGreaterEqual(rep.summary.total_warnings, 1)


if __name__ == "__main__":
    unittest.main()
