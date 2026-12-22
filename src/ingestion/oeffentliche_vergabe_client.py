"""Client für die Open-Data-Export-API von oeffentlichevergabe.de (OCDS)."""

from datetime import date, datetime, timedelta
import io
import json
import logging
from pathlib import Path
from typing import Any, Optional
import zipfile

import requests

from src.models.company_profile import CompanyProfile

logger = logging.getLogger(__name__)


class OeffentlicheVergabeClient:
    """HTTP-Client für den nationalen Bekanntmachungsservice oeffentlichevergabe.de."""

    BASE_URL: str = "https://www.oeffentlichevergabe.de/api/notice-exports"
    EXPORT_FORMAT: str = "ocds.zip"
    ACCEPT_HEADER: str = "application/vnd.bekanntmachungsservice.ocds.zip+zip"

    def __init__(
        self,
        base_url: str = BASE_URL,
        raw_output_dir: str | Path = "data/raw",
        timeout_seconds: int = 60,
    ) -> None:
        """Initialisiert den Client mit API-Endpunkt, Archivpfad und Timeout."""
        self.base_url = base_url
        self.raw_output_dir = Path(raw_output_dir)
        self.timeout_seconds = timeout_seconds
        self.last_total_fetched: int = 0
        self.last_rejected_non_tender: int = 0

    @staticmethod
    def is_open_tender(notice: dict[str, Any]) -> bool:
        """Prüft strikt, ob ein OCDS-Package eine echte offene Ausschreibung ('tender') ist.

        Schließt vergebene Aufträge ('award'/'contract'), Vorabinformationen ('planning'),
        Einträge ohne 'tag' sowie Releases mit bereits gefüllten `awards`/`contracts` aus.
        """
        releases = notice.get("releases")
        if isinstance(releases, list) and releases and isinstance(releases[0], dict):
            release = releases[0]
        elif isinstance(notice, dict):
            release = notice
        else:
            return False

        tags = release.get("tag")
        if not isinstance(tags, list) or not tags:
            return False

        normalized_tags = {str(t).strip().lower() for t in tags if t is not None}
        if "tender" not in normalized_tags:
            return False
        if normalized_tags & {"award", "contract", "planning"}:
            return False

        if release.get("awards") or release.get("contracts"):
            return False

        return True

    @staticmethod
    def extract_cpv_codes(notice: dict[str, Any]) -> list[str]:
        """Extrahiert alle eindeutigen CPV-Codes aus einem OCDS-Release-Package."""
        releases = notice.get("releases")
        if not isinstance(releases, list):
            releases = [notice]

        codes: list[str] = []
        seen: set[str] = set()

        def _collect(entry: Any) -> None:
            if not isinstance(entry, dict):
                return
            scheme = str(entry.get("scheme", "CPV")).strip().upper()
            if scheme and scheme != "CPV":
                return
            code = str(entry.get("id", "")).strip()
            if code and code not in seen:
                seen.add(code)
                codes.append(code)

        for release in releases:
            if not isinstance(release, dict):
                continue
            tender = release.get("tender")
            if not isinstance(tender, dict):
                continue

            _collect(tender.get("classification"))
            for extra in tender.get("additionalClassifications") or []:
                _collect(extra)

            for item in tender.get("items") or []:
                if not isinstance(item, dict):
                    continue
                _collect(item.get("classification"))
                for extra in item.get("additionalClassifications") or []:
                    _collect(extra)

        return codes

    @staticmethod
    def extract_title(notice: dict[str, Any]) -> str:
        """Extrahiert den Ausschreibungstitel aus dem ersten OCDS-Release."""
        releases = notice.get("releases")
        if isinstance(releases, list) and releases:
            first_release = releases[0]
            if isinstance(first_release, dict):
                tender = first_release.get("tender")
                if isinstance(tender, dict) and tender.get("title"):
                    return str(tender["title"]).strip()
        tender = notice.get("tender")
        if isinstance(tender, dict) and tender.get("title"):
            return str(tender["title"]).strip()
        return ""

    @classmethod
    def matches_profile_cpv(
        cls,
        notice: dict[str, Any],
        profile: CompanyProfile,
    ) -> bool:
        """Prüft, ob mindestens ein CPV-Code mit einem Präfix des Profils beginnt."""
        prefixes = [
            p.strip().rstrip("*") for p in profile.cpv_prefixes if p.strip().rstrip("*")
        ]
        if not prefixes:
            return False

        cpv_codes = cls.extract_cpv_codes(notice)
        return any(
            code.startswith(prefix) for code in cpv_codes for prefix in prefixes
        )

    def fetch_daily_notices(
        self,
        pub_day: date,
        profile: Optional[CompanyProfile] = None,
        only_open_tenders: bool = True,
    ) -> list[dict[str, Any]]:
        """Lädt alle Bekanntmachungen eines Tages, archiviert die Rohdaten und filtert optional."""
        params = {
            "pubDay": pub_day.isoformat(),
            "format": self.EXPORT_FORMAT,
        }
        headers = {
            "Accept": self.ACCEPT_HEADER,
        }

        response = requests.get(
            self.base_url,
            params=params,
            headers=headers,
            timeout=self.timeout_seconds,
        )

        if response.status_code in (204, 404) or not response.content:
            logger.info(
                "Keine Bekanntmachungen für %s verfügbar (HTTP %s).",
                pub_day.isoformat(),
                response.status_code,
            )
            self.last_total_fetched = 0
            self.last_rejected_non_tender = 0
            return []

        if not response.ok:
            logger.error(
                "oeffentlichevergabe.de Fehler (%s) für %s: %s",
                response.status_code,
                pub_day.isoformat(),
                response.text[:300],
            )
            raise requests.HTTPError(
                f"oeffentlichevergabe.de Fehler ({response.status_code}) für {pub_day.isoformat()}: {response.text[:300]}",
                response=response,
            )

        self._save_raw_response(pub_day, response.content)
        all_notices = self._parse_ocds_zip(response.content)
        self.last_total_fetched = len(all_notices)

        if only_open_tenders:
            open_notices = [n for n in all_notices if self.is_open_tender(n)]
            self.last_rejected_non_tender = len(all_notices) - len(open_notices)
            logger.info(
                "oeffentlichevergabe.de (%s): %d/%d offene 'tender' übernommen, %d Nicht-tender verworfen.",
                pub_day.isoformat(),
                len(open_notices),
                len(all_notices),
                self.last_rejected_non_tender,
            )
            candidates = open_notices
        else:
            self.last_rejected_non_tender = 0
            candidates = all_notices

        if profile is None:
            return candidates

        return [
            notice
            for notice in candidates
            if self.matches_profile_cpv(notice, profile)
        ]

    def fetch_recent_notices(
        self,
        profile: CompanyProfile,
        days_back: int = 7,
        only_open_tenders: bool = True,
    ) -> list[dict[str, Any]]:
        """Sammelt passende offene Bekanntmachungen der letzten `days_back` abgeschlossenen Tage ein."""
        if days_back < 1:
            raise ValueError("'days_back' muss mindestens 1 sein.")

        today = date.today()
        matched_notices: list[dict[str, Any]] = []
        total_fetched = 0
        total_rejected_non_tender = 0

        # Die Export-API erlaubt nur abgeschlossene Tage in der Vergangenheit (pubDay < heute).
        for offset in range(1, days_back + 1):
            pub_day = today - timedelta(days=offset)
            day_matches = self.fetch_daily_notices(
                pub_day=pub_day,
                profile=profile,
                only_open_tenders=only_open_tenders,
            )
            total_fetched += self.last_total_fetched
            total_rejected_non_tender += self.last_rejected_non_tender
            matched_notices.extend(day_matches)

        self.last_total_fetched = total_fetched
        self.last_rejected_non_tender = total_rejected_non_tender
        return matched_notices

    def _save_raw_response(self, pub_day: date, raw_bytes: bytes) -> Path:
        """Speichert die unveränderte ZIP-Rohantwort mit Datum und Zeitstempel unter data/raw/."""
        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            self.raw_output_dir / f"ov_raw_{pub_day.strftime('%Y%m%d')}_{timestamp}.zip"
        )
        output_path.write_bytes(raw_bytes)
        return output_path

    @staticmethod
    def _parse_ocds_zip(raw_bytes: bytes) -> list[dict[str, Any]]:
        """Entpackt alle OCDS-JSON-Dateien aus dem Tages-ZIP im Arbeitsspeicher."""
        notices: list[dict[str, Any]] = []
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
            for member_name in archive.namelist():
                if not member_name.lower().endswith(".json"):
                    continue
                raw_json = archive.read(member_name).decode("utf-8")
                notices.append(json.loads(raw_json))
        return notices
