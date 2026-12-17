
import pytest

from src.monitoring.performance import PerformanceMonitor


def test_measure_records_successful_stage():
    """Record a successfully completed stage."""

    monitor = PerformanceMonitor()

    with monitor.measure("Embedding"):
        sum(range(1000))

    assert len(monitor.stages) == 1
    assert monitor.stages[0].name == "Embedding"
    assert monitor.stages[0].status == "SUCCESS"
    assert monitor.stages[0].duration_seconds >= 0
    assert monitor.stages[0].error is None


def test_measure_records_multiple_stages():
    """Record multiple stages independently."""

    monitor = PerformanceMonitor()

    with monitor.measure("Embedding"):
        sum(range(100))

    with monitor.measure("Generation"):
        sum(range(200))

    assert [stage.name for stage in monitor.stages] == [
        "Embedding",
        "Generation",
    ]


def test_measure_records_failed_stage():
    """Record the error when a stage fails."""

    monitor = PerformanceMonitor()

    with pytest.raises(ValueError, match="Test failure"):
        with monitor.measure("Generation"):
            raise ValueError("Test failure")

    assert len(monitor.stages) == 1
    assert monitor.stages[0].status == "FAILED"
    assert monitor.stages[0].error == "ValueError: Test failure"


def test_measure_reraises_original_exception():
    """Preserve the original exception after recording the failure."""

    monitor = PerformanceMonitor()

    with pytest.raises(RuntimeError, match="API unavailable"):
        with monitor.measure("Generation"):
            raise RuntimeError("API unavailable")

    assert monitor.stages[0].status == "FAILED"


def test_report_contains_stage_and_total():
    """Include stage metrics and total duration in the report."""

    monitor = PerformanceMonitor()

    with monitor.measure("Embedding"):
        sum(range(1000))

    report = monitor.report()

    assert "RAG REQUEST PERFORMANCE" in report
    assert "Embedding" in report
    assert "SUCCESS" in report
    assert "Total" in report
