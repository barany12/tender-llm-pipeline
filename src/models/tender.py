"""Kanonisches Ausschreibungs-Datenmodell für alle angebundenen Datenquellen."""

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class TenderNotice(BaseModel):
    """Einheitliches Datenmodell für normalisierte öffentliche Ausschreibungen."""

    tender_id: str = Field(
        ...,
        min_length=1,
        description="Eindeutiger Schlüssel, z. B. 'ted:<pub-nr>' oder 'ov:<ocid>'",
    )
    source: Literal["ted", "oeffentlichevergabe"] = Field(
        ...,
        description="Quellportal der Bekanntmachung",
    )
    source_notice_id: str = Field(
        ...,
        min_length=1,
        description="Originale Kennung im Quellsystem (z. B. Publikationsnummer oder OCID)",
    )
    title: str = Field(..., min_length=1, description="Titel der Ausschreibung")
    description: Optional[str] = Field(
        default=None,
        description="Kurz- oder Losbeschreibung der ausgeschriebenen Leistung",
    )
    buyer_name: Optional[str] = Field(
        default=None,
        description="Name des öffentlichen Auftraggebers",
    )
    city: Optional[str] = Field(
        default=None,
        description="Ausführungsort (Stadt oder NUTS-Code als Fallback)",
    )
    postal_code: Optional[str] = Field(
        default=None,
        description="Postleitzahl des Ausführungsorts bzw. Auftraggebers",
    )
    country_code: Optional[str] = Field(
        default="DEU",
        description="ISO-Ländercode des Ausführungsorts",
    )
    cpv_codes: list[str] = Field(
        default_factory=list,
        description="Eindeutige CPV-Klassifikationscodes der Ausschreibung",
    )
    publication_date: Optional[date] = Field(
        default=None,
        description="Veröffentlichungsdatum der Bekanntmachung",
    )
    deadline_date: Optional[datetime] = Field(
        default=None,
        description="Angebots- bzw. Teilnahmefrist als ISO-Zeitstempel",
    )
    document_urls: list[str] = Field(
        default_factory=list,
        description="Extrahierte Links zu Bekanntmachungen oder Vergabeunterlagen",
    )
    pdf_text: Optional[str] = Field(
        default=None,
        description="Extrahierter Volltext aus PDF-Unterlagen (wird in Schritt 1E befüllt)",
    )
    filter_status: Literal["pending", "passed", "rejected"] = Field(
        default="pending",
        description="Aktueller Status im deterministischen Filtering Funnel",
    )
    filter_reason: Optional[str] = Field(
        default=None,
        description="Begründung bei Ablehnung oder Statusänderung in Stufe 2",
    )
    raw_json: str = Field(
        ...,
        description="Kompakter JSON-String der Originaldaten zur Nachvollziehbarkeit",
    )
