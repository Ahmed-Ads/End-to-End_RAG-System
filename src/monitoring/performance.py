
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator


logger = logging.getLogger(__name__)


@dataclass
class StageMetric:
    """Store timing and execution status for one pipeline stage."""

    name: str
    duration_seconds: float
    status: str
    error: str | None = None


@dataclass
class PerformanceMonitor:
    """Measure and report execution time across pipeline stages."""

    stages: list[StageMetric] = field(default_factory=list)
    _start_time: float = field(default_factory=time.perf_counter)

    @contextmanager
    def measure(self, stage_name: str) -> Generator[None, None, None]:
        """Measure a stage and record its duration and execution status."""

        start_time = time.perf_counter()

        try:
            yield
        except Exception as exc:
            duration = time.perf_counter() - start_time

            self.stages.append(
                StageMetric(
                    name=stage_name,
                    duration_seconds=duration,
                    status="FAILED",
                    error=type(exc).__name__,
                )
            )
            raise
        else:
            duration = time.perf_counter() - start_time

            self.stages.append(
                StageMetric(
                    name=stage_name,
                    duration_seconds=duration,
                    status="SUCCESS",
                )
            )

    @property
    def total_duration_seconds(self) -> float:
        """Return the total elapsed time since monitor creation."""

        return time.perf_counter() - self._start_time

    def report(self) -> str:
        """Build a readable performance report for the completed request."""

        lines = [
            "RAG REQUEST PERFORMANCE",
            "-" * 55,
        ]

        for stage in self.stages:
            lines.append(
                f"{stage.name:<22} "
                f"{stage.duration_seconds:>8.2f} s "
                f"[{stage.status}]"
            )

            if stage.error:
                lines.append(f"  Error: {stage.error}")

        lines.extend([
            "-" * 55,
            f"{'Total':<22} "
            f"{self.total_duration_seconds:>8.2f} s",
        ])

        return "\n".join(lines)

    def log_report(self) -> None:
        """Write the performance report to the application logger."""

        logger.info("\n%s", self.report())
