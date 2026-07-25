"""Lettura e riconciliazione degli input e degli output storici."""

from .legacy_excel import LegacyTerritoryOutput, load_legacy_territory_output

__all__ = ["LegacyTerritoryOutput", "load_legacy_territory_output"]
