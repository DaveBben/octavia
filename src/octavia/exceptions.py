"""Custom exceptions for octavia."""


class OctaviaError(Exception):
    """Base exception for octavia errors."""


class ConfigurationError(OctaviaError):
    """Raised when configuration is invalid."""


class TranscriptionError(OctaviaError):
    """Raised when speech to text fails, or takes longer than it may."""


class HAUnreachableError(OctaviaError):
    """Raised when Home Assistant is down, restarting, or does not answer."""


class ModelUnavailableError(OctaviaError):
    """Raised when the model fails, answers badly, or takes longer than it may."""
