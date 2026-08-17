# Deliberately simple, with one branch (divide-by-zero) never exercised by
# tests/test_calculator.py — this file exists to give analyze_coverage and
# detect_flaky_tests something small and predictable with real, non-100% coverage
# to report on.


def add(a: float, b: float) -> float:
    return a + b


def divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b
