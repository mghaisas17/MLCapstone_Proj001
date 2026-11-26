# Original version ported from Mihika's work (branch: origin/claude/clever-carson-l95hmf)
"""Anomaly-detection study: do path-signature representations make anomaly scores
carry information beyond volatility clustering?
"""
import sys
from pathlib import Path

_PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))
