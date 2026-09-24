"""Global logging configuration (mirrors ``xwhy.logger``)."""

import logging

logger = logging.getLogger("geosmile")

logger.addHandler(logging.NullHandler())
