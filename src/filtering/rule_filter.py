"""Deterministischer Regel-Filter (Stufe 2A) und regelbasierte Baseline (FF2)."""

from datetime import date
import json
import logging
from pathlib import Path
import re
import time
from typing import Optional

from geopy.distance import geodesic
from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim
from pydantic import BaseModel, Field

from src.models.company_profile import CompanyProfile
from src.models.tender import TenderNotice

logger = logging.getLogger(__name__)

_NUTS_RE = re.compile(r"^DE[0-9A-Z]{1,3}$")
_PLZ_RE = re.compile(r"\b(\d{5})\b")

# Geografische Zentren aller 38 deutschen NUTS-2-Regionen (Lat, Lon)
_NUTS2_CENTERS: dict[str, tuple[float, float]] = {
    "DE11": (48.7758, 9.1829),   # Stuttgart
    "DE12": (49.0069, 8.4037),   # Karlsruhe
    "DE13": (47.9990, 7.8421),   # Freiburg
    "DE14": (48.5216, 9.0576),   # Tübingen
    "DE21": (48.1351, 11.5820),  # Oberbayern (München)
    "DE22": (48.5442, 12.1469),  # Niederbayern (Landshut)
    "DE23": (49.0134, 12.1016),  # Oberpfalz (Regensburg)
    "DE24": (49.9456, 11.5713),  # Oberfranken (Bayreuth)
    "DE25": (49.4521, 11.0767),  # Mittelfranken (Nürnberg)
    "DE26": (49.7913, 9.9534),   # Unterfranken (Würzburg)
    "DE27": (48.3705, 10.8978),  # Schwaben (Augsburg)
    "DE30": (52.5200, 13.4050),  # Berlin
    "DE40": (52.3906, 13.0645),  # Brandenburg (Potsdam)
    "DE50": (53.0793, 8.8017),   # Bremen
    "DE60": (53.5511, 9.9937),   # Hamburg
    "DE71": (49.8728, 8.6512),   # Darmstadt
    "DE72": (50.5841, 8.6784),   # Gießen
    "DE73": (51.3127, 9.4797),   # Kassel
    "DE80": (53.6355, 11.4012),  # Mecklenburg-Vorpommern (Schwerin)
    "DE91": (52.2689, 10.5268),  # Braunschweig
    "DE92": (52.3759, 9.7320),   # Hannover
    "DE93": (53.2464, 10.4115),  # Lüneburg
    "DE94": (53.1435, 8.2146),   # Weser-Ems (Oldenburg)
    "DEA1": (51.2277, 6.7735),   # Düsseldorf
    "DEA2": (50.9375, 6.9603),   # Köln
    "DEA3": (51.9607, 7.6261),   # Münster
    "DEA4": (51.9385, 8.8732),   # Detmold
    "DEA5": (51.3964, 8.0646),   # Arnsberg
    "DEB1": (50.3569, 7.5890),   # Koblenz
    "DEB2": (49.7499, 6.6371),   # Trier
    "DEB3": (49.9929, 8.2473),   # Rheinhessen-Pfalz (Mainz)
    "DEC0": (49.2402, 6.9969),   # Saarland (Saarbrücken)
    "DED2": (51.0504, 13.7373),  # Dresden
    "DED4": (50.8278, 12.9214),  # Chemnitz
    "DED5": (51.3397, 12.3731),  # Leipzig
    "DEE0": (52.1205, 11.6276),  # Sachsen-Anhalt (Magdeburg)
    "DEF0": (54.3233, 10.1228),  # Schleswig-Holstein (Kiel)
    "DEG0": (50.9848, 11.0299),  # Thüringen (Erfurt)
}

# Fallback-Zentren für deutsche NUTS-1-Bundesländer (Lat, Lon)
_NUTS1_CENTERS: dict[str, tuple[float, float]] = {
    "DE1": (48.6616, 9.3501),    # Baden-Württemberg
    "DE2": (48.7904, 11.4979),   # Bayern
    "DE3": (52.5200, 13.4050),   # Berlin
    "DE4": (52.4125, 12.5316),   # Brandenburg
    "DE5": (53.0793, 8.8017),    # Bremen
    "DE6": (53.5511, 9.9937),    # Hamburg
    "DE7": (50.6521, 9.1624),    # Hessen
    "DE8": (53.6127, 12.4296),   # Mecklenburg-Vorpommern
    "DE9": (52.6367, 9.8451),    # Niedersachsen
    "DEA": (51.4332, 7.6616),    # Nordrhein-Westfalen
    "DEB": (50.1183, 7.3090),    # Rheinland-Pfalz
    "DEC": (49.3964, 7.0230),    # Saarland
    "DED": (51.1045, 13.2017),   # Sachsen
    "DEE": (51.9503, 11.6923),   # Sachsen-Anhalt
    "DEF": (54.2194, 9.6961),    # Schleswig-Holstein
    "DEG": (50.9014, 11.0348),   # Thüringen
}


class RuleFilterResult(BaseModel):
    """Strukturiertes Ergebnis der 4 unabhängigen Vorfilter-Regeln je Ausschreibung."""

    tender_id: str
    passed: bool
    failed_rules: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    matched_cpvs: list[str] = Field(default_factory=list)
    matched_blacklist: list[str] = Field(default_factory=list)
    distance_km: Optional[float] = None
    execution_time_ms: float


class RuleBasedFilter:
    """Deterministischer Vorfilter (Stufe 2A) und regelbasierte Baseline (FF2)."""

    def __init__(
        self,
        profile: CompanyProfile,
        geo_cache_path: str | Path = "data/processed/geo_cache.json",
        reference_date: Optional[date] = None,
        user_agent: str = "kmu-tender-pipeline-iwi-luh/1.0",
    ) -> None:
        """Initialisiert den Filter mit Unternehmensprofil, Geo-Cache und Stichtagsdatum."""
        self.profile = profile
        self.geo_cache_path = Path(geo_cache_path)
        self.reference_date = reference_date or date.today()
        self.geocoder = Nominatim(user_agent=user_agent, timeout=10)
        self._geo_cache: dict[str, Optional[list[float]]] = self._load_geo_cache()
        self._cache_dirty: bool = False
        self._last_nominatim_call: float = 0.0

        self._cpv_prefixes: list[str] = [
            p.strip().rstrip("*") for p in profile.cpv_prefixes if p.strip().rstrip("*")
        ]
        self._blacklist_patterns: list[tuple[str, re.Pattern[str]]] = [
            (kw, re.compile(rf"(?<!\w){re.escape(kw)}", re.IGNORECASE))
            for kw in profile.keywords_exclude
            if kw.strip()
        ]
        self._positive_patterns: list[tuple[str, re.Pattern[str]]] = [
            (kw, re.compile(rf"(?<!\w){re.escape(kw)}", re.IGNORECASE))
            for kw in profile.keywords_include
            if kw.strip()
        ]
        self._company_coords: Optional[tuple[float, float]] = None

    def _load_geo_cache(self) -> dict[str, Optional[list[float]]]:
        """Lädt den persistenten Geo-Cache, sofern vorhanden."""
        if not self.geo_cache_path.is_file():
            return {}
        try:
            raw = json.loads(self.geo_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Geo-Cache konnte nicht gelesen werden (%s): %s", self.geo_cache_path, exc)
        return {}

    def save_geo_cache(self) -> None:
        """Speichert neue Geocoding-Ergebnisse dauerhaft in `geo_cache.json`."""
        if not self._cache_dirty:
            return
        self.geo_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.geo_cache_path.write_text(
            json.dumps(self._geo_cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._cache_dirty = False

    def _geocode_query(self, query: str) -> Optional[tuple[float, float]]:
        """Löst eine Ortsabfrage über den lokalen Cache oder rate-limitiertes Nominatim auf."""
        cache_key = " ".join(query.strip().lower().split())
        if not cache_key:
            return None

        if cache_key in self._geo_cache:
            cached = self._geo_cache[cache_key]
            return (cached[0], cached[1]) if cached is not None else None

        # Rate-Limiting (1.1s) strikt nur bei echtem Cache-Miss
        elapsed = time.monotonic() - self._last_nominatim_call
        if self._last_nominatim_call > 0 and elapsed < 1.1:
            time.sleep(1.1 - elapsed)

        coords: Optional[tuple[float, float]] = None
        try:
            location = self.geocoder.geocode(query, country_codes="de")
            self._last_nominatim_call = time.monotonic()
            if location is not None:
                coords = (float(location.latitude), float(location.longitude))
        except (GeocoderTimedOut, GeocoderServiceError, OSError) as exc:
            self._last_nominatim_call = time.monotonic()
            logger.warning("Nominatim-Abfrage fehlgeschlagen für '%s': %s", query, exc)
            return None

        self._geo_cache[cache_key] = [coords[0], coords[1]] if coords else None
        self._cache_dirty = True
        self.save_geo_cache()
        return coords

    def _get_company_coords(self) -> Optional[tuple[float, float]]:
        """Ermittelt und cached die Koordinaten des Unternehmensstandorts."""
        if self._company_coords is not None:
            return self._company_coords

        loc = self.profile.location
        queries = [
            f"{loc.postal_code} {loc.city}, Germany",
            f"{loc.city}, Germany",
        ]
        for query in queries:
            coords = self._geocode_query(query)
            if coords is not None:
                self._company_coords = coords
                return coords
        return None

    def _resolve_tender_coords(
        self, tender: TenderNotice
    ) -> Optional[tuple[float, float]]:
        """Mehrstufige Ortsauflösung: NUTS-Lookup -> PLZ+Ort -> Ort/PLZ via Nominatim."""
        city = (tender.city or "").strip()
        postal_code = (tender.postal_code or "").strip()

        # Stufe 1: Direkte lokale NUTS-1/NUTS-2-Auflösung (ohne API-Aufruf)
        if city and _NUTS_RE.match(city.upper()) and not postal_code:
            code = city.upper()
            if len(code) >= 4 and code[:4] in _NUTS2_CENTERS:
                return _NUTS2_CENTERS[code[:4]]
            if len(code) >= 3 and code[:3] in _NUTS1_CENTERS:
                return _NUTS1_CENTERS[code[:3]]

        # Stufe 2: Strukturierte Adressabfragen für Nominatim (+ Cache)
        queries: list[str] = []
        if postal_code and city:
            if city.startswith(postal_code):
                queries.append(f"{city}, Germany")
            else:
                queries.append(f"{postal_code} {city}, Germany")
            queries.append(f"{postal_code}, Germany")
            queries.append(f"{city}, Germany")
        elif postal_code:
            queries.append(f"{postal_code}, Germany")
        elif city:
            queries.append(f"{city}, Germany")
            for embedded_plz in _PLZ_RE.findall(city):
                plz_query = f"{embedded_plz}, Germany"
                if plz_query not in queries:
                    queries.append(plz_query)

        for query in queries:
            coords = self._geocode_query(query)
            if coords is not None:
                return coords
        return None

    def _check_deadline(
        self,
        tender: TenderNotice,
        failed_rules: list[str],
        warnings: list[str],
    ) -> None:
        """Prüft, ob die Angebotsfrist noch mindestens `min_days_until_deadline` Tage beträgt."""
        if tender.deadline_date is None:
            warnings.append("missing_deadline")
            return

        days_remaining = (tender.deadline_date.date() - self.reference_date).days
        if days_remaining < self.profile.min_days_until_deadline:
            failed_rules.append("deadline_check")

    def _check_cpv(
        self,
        tender: TenderNotice,
        failed_rules: list[str],
        warnings: list[str],
    ) -> list[str]:
        """Prüft CPV-Präfix-Übereinstimmung (bei fehlenden CPVs Fallback auf Positiv-Keywords)."""
        if tender.cpv_codes:
            matched = [
                code
                for code in tender.cpv_codes
                if any(code.startswith(prefix) for prefix in self._cpv_prefixes)
            ]
            if not matched:
                failed_rules.append("cpv_check")
            return matched

        text = f"{tender.title}\n{tender.description or ''}"
        if any(pattern.search(text) for _, pattern in self._positive_patterns):
            warnings.append("cpv_missing_keyword_fallback")
            return []

        failed_rules.append("cpv_check")
        return []

    def _check_blacklist(
        self,
        tender: TenderNotice,
        failed_rules: list[str],
    ) -> list[str]:
        """Prüft Titel und Kurzbeschreibung case-insensitiv gegen `blacklist_keywords`."""
        text = f"{tender.title}\n{tender.description or ''}"
        matched = [
            kw for kw, pattern in self._blacklist_patterns if pattern.search(text)
        ]
        if matched:
            failed_rules.append("blacklist_check")
        return matched

    def _check_geo_radius(
        self,
        tender: TenderNotice,
        failed_rules: list[str],
        warnings: list[str],
    ) -> Optional[float]:
        """Berechnet die Luftlinie zum Firmensitz und prüft `max_radius_km`."""
        if self.profile.location.nationwide or self.profile.location.max_radius_km is None:
            return None

        company_coords = self._get_company_coords()
        tender_coords = self._resolve_tender_coords(tender)

        if company_coords is None or tender_coords is None:
            warnings.append("unknown_location")
            return None

        distance_km = round(geodesic(company_coords, tender_coords).kilometers, 1)
        if distance_km > self.profile.location.max_radius_km:
            failed_rules.append("geo_radius_check")
        return distance_km

    def evaluate(self, tender: TenderNotice) -> RuleFilterResult:
        """Führt alle 4 Prüfregeln unabhängig aus und liefert ein strukturiertes Ergebnis."""
        start = time.perf_counter()
        failed_rules: list[str] = []
        warnings: list[str] = []

        self._check_deadline(tender, failed_rules, warnings)
        matched_cpvs = self._check_cpv(tender, failed_rules, warnings)
        matched_blacklist = self._check_blacklist(tender, failed_rules)
        distance_km = self._check_geo_radius(tender, failed_rules, warnings)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return RuleFilterResult(
            tender_id=tender.tender_id,
            passed=len(failed_rules) == 0,
            failed_rules=failed_rules,
            warnings=warnings,
            matched_cpvs=matched_cpvs,
            matched_blacklist=matched_blacklist,
            distance_km=distance_km,
            execution_time_ms=elapsed_ms,
        )

    def evaluate_batch(self, tenders: list[TenderNotice]) -> list[RuleFilterResult]:
        """Bewertet eine Liste von Ausschreibungen und persistiert den Geo-Cache."""
        results = [self.evaluate(tender) for tender in tenders]
        self.save_geo_cache()
        return results
