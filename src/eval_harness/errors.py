"""Exception types raised across the evaluation harness."""

from __future__ import annotations


class EvalHarnessError(Exception):
    """Base class for all errors raised by this package."""


class DatasetValidationError(EvalHarnessError):
    """Raised when a dataset file fails schema validation."""


class RunNotFoundError(EvalHarnessError):
    """Raised when a requested run file cannot be located or parsed."""


class ProviderConfigurationError(EvalHarnessError):
    """Raised when an LLM provider is requested without the config it needs."""
