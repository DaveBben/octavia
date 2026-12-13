"""Custom exceptions for octavia."""


class OctaviaError(Exception):
    """Base exception for octavia errors."""


class ConfigurationError(OctaviaError):
    """Raised when configuration is invalid."""
