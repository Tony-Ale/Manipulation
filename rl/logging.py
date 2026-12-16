"""SB3 logging with exact-step evaluation events and unchanged rollout averages."""

from pathlib import Path

from stable_baselines3.common.logger import TensorBoardOutputFormat, configure
from stable_baselines3.common.utils import get_latest_run_id


def configure_logger(output, settings, name):
    """Store detailed metrics in CSV and optionally TensorBoard."""
    logger = configure(str(output), ["csv"])
    try:
        if settings["tensorboard"]:
            root = Path(output) / "tensorboard"
            index = get_latest_run_id(str(root), name) + 1
            logger.output_formats.append(TensorBoardOutputFormat(str(root / f"{name}_{index}")))
    except BaseException:
        logger.close()
        raise
    return logger


def record_evaluation(logger, metrics, step):
    """Write evaluation at its actual step without dumping training accumulators.

    CSV values still join the next regular dump. Excluding TensorBoard
    there prevents duplicate evaluation points with a later rollout timestamp.
    """
    for name, value in metrics.items():
        logger.record(name, value, exclude="tensorboard")
    for output in logger.output_formats:
        if isinstance(output, TensorBoardOutputFormat):
            output.write(metrics, {name: () for name in metrics}, step)
