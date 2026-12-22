"""Client für die offizielle TED Search API v3 (api.ted.europa.eu)."""

from datetime import date, datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Any, Optional

import requests

from src.models.company_profile import CompanyProfile

logger = logging.getLogger(__name__)

DEFAULT_FIELDS: list[str] = [
    "publication-number",
    "publication-date",
    "notice-title",
    "classification-cpv",
    "place-of-performance",
    "deadline-receipt-tender-date-lot",
    "buyer-name",
    "description-lot",
    "links",
]


class TedClient:
    """HTTP-Client zur Abfrage öffentlicher Bekanntmachungen über die TED Search API v3."""

    BASE_URL: str = "https://api.ted.europa.eu/v3/notices/search"

    def __init__(
        self,
        base_url: str = BASE_URL,
        raw_output_dir: str | Path = "data/raw",
        timeout_seconds: int = 30,
        fields: list[str] | None = None,
    ) -> None:
        """Initialisiert den TED-Client mit Endpunkt, Archivpfad und Zielfeldern."""
        self.base_url = base_url
        self.raw_output_dir = Path(raw_output_dir)
        self.timeout_seconds = timeout_seconds
        self.fields = list(fields) if fields is not None else list(DEFAULT_FIELDS)

    def build_query(
        self,
        profile: CompanyProfile,
        notice_type: str = "cn-standard",
        days_back: Optional[int] = 30,
    ) -> str:
        """Erstellt einen TED-Expert-Search-Query-String aus einem Unternehmensprofil."""
        country_code = profile.location.country_code.strip().upper()
        cpv_terms = []
        for prefix in profile.cpv_prefixes:
            cleaned = prefix.strip()
            if not cleaned:
                continue
            cpv_terms.append(cleaned if cleaned.endswith("*") else f"{cleaned}*")

        if not cpv_terms:
            raise ValueError("CompanyProfile muss mindestens ein gültiges CPV-Präfix enthalten.")

        clauses = [
            f"place-of-performance = {country_code}",
            f"notice-type = {notice_type}",
        ]
        if days_back is not None:
            if days_back < 0:
                raise ValueError("'days_back' darf nicht negativ sein.")
            start_date = (date.today() - timedelta(days=days_back)).strftime("%Y%m%d")
            clauses.append(f"publication-date >= {start_date}")

        cpv_clause = " OR ".join(cpv_terms)
        clauses.append(f"classification-cpv = ({cpv_clause})")
        return " AND ".join(clauses)

    def search_notices(
        self,
        profile: CompanyProfile,
        limit: int = 10,
        page: int = 1,
        notice_type: str = "cn-standard",
        days_back: Optional[int] = 30,
    ) -> dict[str, Any]:
        """Ruft Bekanntmachungen von TED ab und archiviert die rohe JSON-Antwort."""
        query = self.build_query(
            profile,
            notice_type=notice_type,
            days_back=days_back,
        )
        payload: dict[str, Any] = {
            "query": query,
            "fields": self.fields,
            "limit": limit,
            "page": page,
        }
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        response = requests.post(
            self.base_url,
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        if not response.ok:
            logger.error(
                "TED API Fehler (%s) für Query '%s': %s",
                response.status_code,
                query,
                response.text,
            )
            raise requests.HTTPError(
                f"TED API Fehler ({response.status_code}): {response.text}",
                response=response,
            )

        data: dict[str, Any] = response.json()
        self._save_raw_response(data)
        return data

    def _save_raw_response(self, data: dict[str, Any]) -> Path:
        """Speichert die rohe API-Antwort mit Zeitstempel unter data/raw/."""
        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.raw_output_dir / f"ted_raw_{timestamp}.json"
        output_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path
