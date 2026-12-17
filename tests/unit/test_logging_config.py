import logging

import pytest

from src.config.logging_config import configure_logging


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
    ],
)
def test_configure_logging_sets_root_level(level, expected):
    """Configure the root logger with the requested level."""

    configure_logging(level)

    assert logging.getLogger().level == expected


def test_configure_logging_rejects_invalid_level():
    """Reject unsupported logging levels."""

    with pytest.raises(ValueError, match="Invalid logging level"):
        configure_logging("INVALID")