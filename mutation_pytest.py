"""Classify fixture failures during mutation testing."""

import pytest


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Stop the worker if setup or teardown failed."""
    if report.failed and report.when in {"setup", "teardown"}:
        pytest.exit(
            f"{report.when} failed for {report.nodeid}",
            returncode=pytest.ExitCode.INTERNAL_ERROR,
        )
