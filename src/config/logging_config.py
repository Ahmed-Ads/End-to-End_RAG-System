import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure the application's root logger."""
    
    numeric_level = getattr(logging, level, None)
    
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")
    
    logging.basicConfig(
        level=numeric_level,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    logging.getLogger().setLevel(numeric_level)