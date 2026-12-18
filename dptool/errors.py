"""Shared exception types."""

from __future__ import annotations

__all__ = ["ConversionError"]


class ConversionError(RuntimeError):
    """Raised when a supported asset cannot be converted."""
