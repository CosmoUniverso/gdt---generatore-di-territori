from __future__ import annotations


class TerritoriError(RuntimeError):
    """Errore operativo leggibile dalla CLI."""

    exit_code = 2


class ConfigurationError(TerritoriError):
    exit_code = 3


class InputValidationError(TerritoriError):
    exit_code = 4


class DataQualityError(TerritoriError):
    exit_code = 5


class GenerationError(TerritoriError):
    exit_code = 6


class PublishGateError(TerritoriError):
    exit_code = 7
