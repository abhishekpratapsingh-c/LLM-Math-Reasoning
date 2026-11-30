"""
Root entry point and wrapper for the Streamlit Web Application.
Enables running `streamlit run streamlit_app.py` or importing from project root.
"""
import os
import sys

# Ensure src/ and app/ directories are in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
APP_DIR = os.path.join(ROOT_DIR, "app")

for d in (ROOT_DIR, SRC_DIR, APP_DIR):
    if d not in sys.path and os.path.isdir(d):
        sys.path.insert(0, d)

# Re-export key functions and variables for tests and direct usage
from app.streamlit_app import (
    PRESET_SAMPLES,
    smart_math_solver,
    main,
)

if __name__ == "__main__":
    main()
