"""Einheitliche Pydantic-v2-Bewertungsschemata für den modellagnostischen LLM-Vergleich."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractedEntities(BaseModel):
    """Strukturierte Eckdaten, die texttreu aus der Ausschreibung extrahiert werden."""

    gewerk_kategorie: str = Field(
        ...,
        description="Fachliche Einordnung des Hauptgewerks, z. B. 'Elektroinstallation / Stark- und Schwachstrom'",
    )
    ausfuehrungsort: str = Field(
        ...,
        description="Ausführungsort/PLZ laut Ausschreibungstext oder 'nicht angegeben'",
    )
    angebotsfrist: str = Field(
        ...,
        description="Angebots- bzw. Teilnahmefrist laut Text oder 'nicht angegeben'",
    )
    geschaetzter_umfang_oder_lose: str = Field(
        ...,
        description="Losnummer, Leistungsmerkmale oder Umfang laut Text, sonst 'nicht angegeben'",
    )
    besondere_anforderungen: list[str] = Field(
        default_factory=list,
        description="Explizit genannte Zertifizierungen, Nachweise, Mindestumsätze oder Fristen",
    )


class TenderAssessment(BaseModel):
    """Strukturierte semantische Bewertung einer Ausschreibung gegen ein Unternehmensprofil."""

    relevance_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Relevanz-Score von 0 (völlig unpassend) bis 100 (perfekte fachliche Passung)",
    )
    is_relevant: bool = Field(
        ...,
        description="True, wenn die ausgeschriebene Leistung inhaltlich-fachlich zum Gewerk des Profils passt",
    )
    ko_triggered: bool = Field(
        ...,
        description="True, wenn ein geografisches, terminliches oder fachliches K.O.-Kriterium verletzt ist",
    )
    ko_reasons: list[str] = Field(
        default_factory=list,
        description="Konkrete, im Text oder in den Metadaten belegte K.O.-Gründe (leer, falls ko_triggered=False)",
    )
    extracted_entities: ExtractedEntities = Field(
        ...,
        description="Aus dem Ausschreibungstext extrahierte Eckdaten",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        description="Kompakte, strikt texttreue Begründung für die Bid/No-Bid-Entscheidung in 2–4 Sätzen",
    )


class ScoringMetadata(BaseModel):
    """Telemetrie-, Laufzeit- und Kostendaten für Wirtschaftlichkeits- & Modellvergleich (FF2/FF3)."""

    model_name: str
    model_class: Literal["closed_source", "open_source"]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_eur: float = 0.0
    parse_success: bool = True
    error_message: Optional[str] = None


class ScoringResult(BaseModel):
    """Vollständiges Bewertungsergebnis einer Ausschreibung inkl. Telemetrie."""

    tender_id: str
    assessment: Optional[TenderAssessment] = None
    metadata: ScoringMetadata
