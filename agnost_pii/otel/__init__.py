"""OpenTelemetry integration: `PIIRedactingSpanProcessor`."""
try:
    import opentelemetry.sdk.trace  # noqa: F401
except ImportError as e:
    raise ImportError('agnost_pii.otel needs OpenTelemetry: pip install "agnost-pii[otel]"') from e

from .span_processor import PIIRedactingSpanProcessor

__all__ = ["PIIRedactingSpanProcessor"]
