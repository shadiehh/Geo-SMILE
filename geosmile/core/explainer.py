"""Base class for explainers (mirrors ``xwhy.core.explainer``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from geosmile.core.config import ExplainerConfig
from geosmile.core.result import BaseXWhyResult


class BaseExplainer(ABC):
    """Abstract base class for all explainers.

    Same interface as XWhy's ``BaseExplainer``: a config at construction and an
    ``explain(instance, **kwargs)`` method returning a result.
    """

    def __init__(
        self,
        config: ExplainerConfig | None = None,
    ) -> None:
        """Initialize the explainer.

        Args:
            config: Explainer configuration object.

        """
        self.config = config

    @abstractmethod
    def explain(
        self,
        instance: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> BaseXWhyResult:
        """Generate an explanation for the given input.

        Args:
            instance: Input to explain.
            **kwargs: Additional explainer-specific arguments.

        Returns:
            Structured explanation result.

        Raises:
            NotImplementedError: If the subclass does not implement this method.

        """
        raise NotImplementedError("Subclasses must implement explain method.")
