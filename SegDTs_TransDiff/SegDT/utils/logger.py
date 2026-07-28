import sys
import logging
import torch.distributed as dist
from loguru import logger

class InterceptHandler(logging.Handler):

    def emit(self, record):
        loguru_level = logger.level(record.levelname).name
        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        log = logger.opt(depth=depth, exception=record.exc_info)
        log.log(loguru_level, record.getMessage())

logging.basicConfig(handlers=[InterceptHandler()], level=0)

def create_logger():
    logging.root.handlers = [InterceptHandler()]
    logging.root.setLevel('INFO')

    logger.remove()

    def log0(msg, level='INFO'):
        if dist.get_rank() == 0:
            logger.log(level, msg)

    logger.log0 = log0

def init_logger(logging_dir):
    logger.remove()
    level_colors = {
        "DEBUG": "<cyan>{message}</cyan>",
        "INFO": "<green>{message}</green>",
        "WARNING": "<yellow>{message}</yellow>",
        "ERROR": "<red>{message}</red>",
        "CRITICAL": "<bold red>{message}</bold red>",
    }

    for level, color_format in level_colors.items():
        logger.add(sys.stdout, 
                   level=level, 
                   colorize=True,
                   filter=lambda record, level=level: record["level"].name == level,
                   format="{time:YYYY-MM-DD HH:mm:ss} | {level} | " + color_format)

    logger.add(
        f"{logging_dir}/log.txt", 
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | {level} | {message}",
        level="INFO",
        rotation="10 MB", 
        backtrace=True, 
        diagnose=True
    )

create_logger()

__all__ = [
    'logger',
    'init_logger'
]