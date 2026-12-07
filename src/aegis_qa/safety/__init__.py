"""AI Safety & beyond-pass/fail evaluators for groundedness, hallucinations, injection, and PII."""

from aegis_qa.safety.groundedness import GroundednessReport, evaluate_groundedness
from aegis_qa.safety.hallucination import HallucinationReport, detect_hallucinations
from aegis_qa.safety.injection import (
    InjectionCase,
    InjectionReport,
    evaluate_injection_resilience,
)
from aegis_qa.safety.pii import PiiFinding, PiiScanReport, scan_pii

__all__ = [
    "GroundednessReport",
    "HallucinationReport",
    "InjectionCase",
    "InjectionReport",
    "PiiFinding",
    "PiiScanReport",
    "detect_hallucinations",
    "evaluate_groundedness",
    "evaluate_injection_resilience",
    "scan_pii",
]
