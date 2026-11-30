"""
pytest configuration and path setup.
Ensures src/ and all its subpackages, benchmarks, and app are available on sys.path.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
MATH_REASONING_DIR = os.path.join(SRC_DIR, "math_reasoning")

dirs_to_add = [
    PROJECT_ROOT,
    SRC_DIR,
    MATH_REASONING_DIR,
    os.path.join(MATH_REASONING_DIR, "symbolic"),
    os.path.join(MATH_REASONING_DIR, "detectors"),
    os.path.join(MATH_REASONING_DIR, "pipeline"),
    os.path.join(MATH_REASONING_DIR, "feedback"),
    os.path.join(PROJECT_ROOT, "benchmarks"),
    os.path.join(PROJECT_ROOT, "app"),
]

for d in dirs_to_add:
    if d not in sys.path and os.path.isdir(d):
        sys.path.insert(0, d)
