"""Datenmodelle zur Konfiguration beliebiger Unternehmensprofile."""

from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, BaseModel, Field, model_validator


class LocationConfig(BaseModel):
    """Standort- und Einsatzradius-Konfiguration eines Bauunternehmens."""

    city: str = Field(..., min_length=1, description="Stadt des Firmensitzes")
    postal_code: str = Field(
        ..., min_length=1, description="Postleitzahl des Firmensitzes"
    )
    country_code: str = Field(
        default="DEU",
        min_length=2,
        max_length=3,
        description="ISO-Ländercode, z. B. DE oder DEU",
    )
    nationwide: bool = Field(
        default=False,
        description="Wenn True, wird der Geo-Radius-Filter deaktiviert",
    )
    max_radius_km: Optional[float] = Field(
        default=None,
        gt=0,
        description="Maximaler Einsatzradius in km (relevant bei nationwide=False)",
    )

    @model_validator(mode="after")
    def validate_radius_for_regional_scope(self) -> "LocationConfig":
        """Stellt sicher, dass bei regionaler Begrenzung ein Radius definiert ist."""
        if not self.nationwide and self.max_radius_km is None:
            raise ValueError(
                "Wenn 'nationwide' auf False steht, muss 'max_radius_km' gesetzt sein."
            )
        return self


class CompanyProfile(BaseModel):
    """Generisches Unternehmensprofil für Vorfilterung, Baselines und LLM-Bewertung."""

    company_name: str = Field(..., min_length=1, description="Name des Unternehmens")
    description: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("description", "profile_description"),
        description="Beschreibung des Leistungsprofils für Embedding-Baseline und LLM-Matching",
    )
    location: LocationConfig = Field(
        ..., description="Standort- und Radiuskonfiguration des Betriebs"
    )
    cpv_prefixes: list[str] = Field(
        ...,
        min_length=1,
        description="Relevante CPV-Code-Präfixe für den Gewerk-Vorfilter",
    )
    keywords_include: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("keywords_include", "positive_keywords"),
        description="Positiv-Stichwörter für das Fachgebiet",
    )
    keywords_exclude: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("keywords_exclude", "blacklist_keywords"),
        description="Blacklist-Wörter für den harten Vorfilter",
    )
    min_days_until_deadline: int = Field(
        default=3,
        ge=0,
        validation_alias=AliasChoices(
            "min_days_until_deadline", "min_days_to_deadline"
        ),
        description="Mindestrestlaufzeit in Tagen bis Angebotsabgabe",
    )
    certifications_and_capabilities: list[str] = Field(
        default_factory=list,
        description="Vorhandene Zertifizierungen und technische Fähigkeiten",
    )
    ko_criteria: list[str] = Field(
        default_factory=list,
        description="Unternehmensspezifische Ausschlusskriterien für die semantische Prüfung",
    )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CompanyProfile":
        """Liest eine JSON-Konfigurationsdatei ein und validiert sie gegen das Schema."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Unternehmensprofil-Datei nicht gefunden: {file_path}"
            )
        raw_json = file_path.read_text(encoding="utf-8")
        return cls.model_validate_json(raw_json)
