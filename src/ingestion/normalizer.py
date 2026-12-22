"""Normalisierung von Rohdaten aus TED und oeffentlichevergabe.de in TenderNotice."""

from datetime import date, datetime
import json
import re
from typing import Any, Optional

from src.ingestion.oeffentliche_vergabe_client import OeffentlicheVergabeClient
from src.models.tender import TenderNotice

_DATE_WITH_OFFSET_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})([+-]\d{2}:\d{2}|Z)$")


def _deduplicate(items: list[str]) -> list[str]:
    """Entfernt Dubletten und leere Einträge unter Beibehaltung der Reihenfolge."""
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _extract_ted_text(value: Any, join_separator: str = "\n\n") -> Optional[str]:
    """Extrahiert bevorzugt deutschen Text aus TED-Mehrsprachenfeldern."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, list):
        parts = [_extract_ted_text(v, join_separator) for v in value]
        cleaned_parts = [p for p in parts if p]
        return join_separator.join(_deduplicate(cleaned_parts)) or None
    if isinstance(value, dict):
        for lang_key in ("deu", "DEU", "ger", "GER", "eng", "ENG"):
            if lang_key in value:
                extracted = _extract_ted_text(value[lang_key], join_separator)
                if extracted:
                    return extracted
        for fallback_val in value.values():
            extracted = _extract_ted_text(fallback_val, join_separator)
            if extracted:
                return extracted
    return None


def _parse_iso_date(value: Any) -> Optional[date]:
    """Parst Datums- oder Zeitstempel-Strings (inkl. 'YYYY-MM-DD+01:00') als date."""
    if value is None:
        return None
    if isinstance(value, list):
        for item in value:
            parsed = _parse_iso_date(item)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) >= 10:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None
    return None


def _parse_iso_datetime(value: Any) -> Optional[datetime]:
    """Parst ISO-Datum/Zeit-Strings (inkl. 'YYYY-MM-DD+01:00' oder 'Z') als datetime."""
    if value is None:
        return None
    if isinstance(value, list):
        for item in value:
            parsed = _parse_iso_datetime(item)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)

    text = str(value).strip()
    if not text:
        return None

    match = _DATE_WITH_OFFSET_RE.match(text)
    if match:
        date_part, offset_part = match.groups()
        text = f"{date_part}T00:00:00{offset_part}"

    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        parsed_date = _parse_iso_date(text)
        if parsed_date is not None:
            return datetime(parsed_date.year, parsed_date.month, parsed_date.day)
        return None


def _extract_ted_links(links_obj: Any) -> list[str]:
    """Extrahiert bevorzugt deutsche PDF- und HTML-Links aus dem TED-links-Objekt."""
    if not isinstance(links_obj, dict):
        return []

    urls: list[str] = []
    for category in ("pdf", "pdfs", "html", "htmlDirect"):
        lang_map = links_obj.get(category)
        if not isinstance(lang_map, dict):
            continue
        selected: Optional[str] = None
        for lang in ("DEU", "deu", "ENG", "eng", "MUL", "mul"):
            candidate = lang_map.get(lang)
            if isinstance(candidate, str) and candidate.strip():
                selected = candidate.strip()
                break
        if selected is None:
            for candidate in lang_map.values():
                if isinstance(candidate, str) and candidate.strip():
                    selected = candidate.strip()
                    break
        if selected:
            urls.append(selected)

    return _deduplicate(urls)


def _extract_ted_location(
    raw_notice: dict[str, Any],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extrahiert (city_or_nuts, postal_code, country_code) aus einem TED-Notice-Dict."""
    city = _extract_ted_text(raw_notice.get("place-of-performance-city-lot"), ", ")
    postal_code = _extract_ted_text(
        raw_notice.get("place-of-performance-post-code-lot"), ", "
    )
    country_code: Optional[str] = None
    nuts_fallback: Optional[str] = None

    places = raw_notice.get("place-of-performance")
    if isinstance(places, str):
        places = [places]
    if isinstance(places, list):
        for entry in places:
            token = str(entry).strip()
            if not token:
                continue
            if len(token) == 3 and token.isalpha() and token.isupper():
                if country_code is None:
                    country_code = token
            elif nuts_fallback is None:
                nuts_fallback = token

    return city or nuts_fallback, postal_code, country_code or "DEU"


def normalize_ted_notice(raw_notice: dict[str, Any]) -> TenderNotice:
    """Transformiert ein rohes TED-API-v3-Notice-Dict in ein kanonisches TenderNotice."""
    pub_number = str(raw_notice.get("publication-number", "")).strip()
    if not pub_number:
        raise ValueError("TED-Notice enthält keine gültige 'publication-number'.")

    title = _extract_ted_text(raw_notice.get("notice-title"), " – ") or pub_number
    description = _extract_ted_text(raw_notice.get("description-lot"))
    buyer_name = _extract_ted_text(raw_notice.get("buyer-name"), "; ")
    city, postal_code, country_code = _extract_ted_location(raw_notice)

    raw_cpvs = raw_notice.get("classification-cpv") or []
    if isinstance(raw_cpvs, str):
        raw_cpvs = [raw_cpvs]
    cpv_codes = _deduplicate([str(code) for code in raw_cpvs])

    pub_date = _parse_iso_date(raw_notice.get("publication-date"))
    deadline_dt = _parse_iso_datetime(
        raw_notice.get("deadline-receipt-tender-date-lot")
    )
    document_urls = _extract_ted_links(raw_notice.get("links"))

    return TenderNotice(
        tender_id=f"ted:{pub_number}",
        source="ted",
        source_notice_id=pub_number,
        title=title,
        description=description,
        buyer_name=buyer_name,
        city=city,
        postal_code=postal_code,
        country_code=country_code,
        cpv_codes=cpv_codes,
        publication_date=pub_date,
        deadline_date=deadline_dt,
        document_urls=document_urls,
        raw_json=json.dumps(raw_notice, ensure_ascii=False, separators=(",", ":")),
    )


def _extract_ov_address(
    release: dict[str, Any],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extrahiert (city, postal_code, country_code) aus OCDS-Items oder Buyer-Adresse."""
    tender = release.get("tender") or {}
    candidate_addresses: list[dict[str, Any]] = []

    for item in tender.get("items") or []:
        if not isinstance(item, dict):
            continue
        single_addr = item.get("deliveryAddress")
        if isinstance(single_addr, dict):
            candidate_addresses.append(single_addr)
        multi_addrs = item.get("deliveryAddresses")
        if isinstance(multi_addrs, list):
            candidate_addresses.extend(a for a in multi_addrs if isinstance(a, dict))

    buyer = release.get("buyer")
    if isinstance(buyer, dict) and isinstance(buyer.get("address"), dict):
        candidate_addresses.append(buyer["address"])

    for party in release.get("parties") or []:
        if isinstance(party, dict) and isinstance(party.get("address"), dict):
            candidate_addresses.append(party["address"])

    city: Optional[str] = None
    postal_code: Optional[str] = None
    country_code: Optional[str] = None

    for addr in candidate_addresses:
        if city is None and addr.get("locality"):
            city = str(addr["locality"]).strip() or None
        if postal_code is None and addr.get("postalCode"):
            postal_code = str(addr["postalCode"]).strip() or None
        if country_code is None and addr.get("countryName"):
            country_code = str(addr["countryName"]).strip().upper() or None
        if city and postal_code and country_code:
            break

    return city, postal_code, country_code or "DEU"


def normalize_ov_notice(
    raw_package: dict[str, Any],
    require_open_tender: bool = True,
) -> TenderNotice:
    """Transformiert ein OCDS-Release-Package von oeffentlichevergabe.de in TenderNotice."""
    if require_open_tender and not OeffentlicheVergabeClient.is_open_tender(raw_package):
        raise ValueError(
            "OCDS-Package ist keine offene Ausschreibung (tag != 'tender' oder enthält bereits awards/contracts)."
        )

    releases = raw_package.get("releases")
    if isinstance(releases, list) and releases and isinstance(releases[0], dict):
        release = releases[0]
    else:
        release = raw_package

    ocid = str(release.get("ocid") or release.get("id") or "").strip()
    if not ocid:
        raise ValueError("OCDS-Package enthält keine gültige 'ocid'.")

    tender = release.get("tender") if isinstance(release.get("tender"), dict) else {}
    title = OeffentlicheVergabeClient.extract_title(raw_package) or ocid

    description_parts: list[str] = []
    if tender.get("description"):
        description_parts.append(str(tender["description"]).strip())
    for lot in tender.get("lots") or []:
        if isinstance(lot, dict) and lot.get("description"):
            description_parts.append(str(lot["description"]).strip())
    description = "\n\n".join(_deduplicate(description_parts)) or None

    buyer_name: Optional[str] = None
    buyer = release.get("buyer")
    if isinstance(buyer, dict) and buyer.get("name"):
        buyer_name = str(buyer["name"]).strip() or None
    if buyer_name is None:
        procuring = tender.get("procuringEntity")
        if isinstance(procuring, dict) and procuring.get("name"):
            buyer_name = str(procuring["name"]).strip() or None

    city, postal_code, country_code = _extract_ov_address(release)
    cpv_codes = OeffentlicheVergabeClient.extract_cpv_codes(raw_package)

    pub_date = _parse_iso_date(release.get("date") or raw_package.get("publishedDate"))

    deadline_raw: Any = None
    tender_period = tender.get("tenderPeriod")
    if isinstance(tender_period, dict) and tender_period.get("endDate"):
        deadline_raw = tender_period.get("endDate")
    if deadline_raw is None:
        for lot in tender.get("lots") or []:
            if isinstance(lot, dict):
                lot_period = lot.get("tenderPeriod")
                if isinstance(lot_period, dict) and lot_period.get("endDate"):
                    deadline_raw = lot_period.get("endDate")
                    break
    deadline_dt = _parse_iso_datetime(deadline_raw)

    doc_urls: list[str] = []
    for doc in tender.get("documents") or []:
        if isinstance(doc, dict) and doc.get("url"):
            doc_urls.append(str(doc["url"]).strip())
    document_urls = _deduplicate(doc_urls)

    return TenderNotice(
        tender_id=f"ov:{ocid}",
        source="oeffentlichevergabe",
        source_notice_id=ocid,
        title=title,
        description=description,
        buyer_name=buyer_name,
        city=city,
        postal_code=postal_code,
        country_code=country_code,
        cpv_codes=cpv_codes,
        publication_date=pub_date,
        deadline_date=deadline_dt,
        document_urls=document_urls,
        raw_json=json.dumps(raw_package, ensure_ascii=False, separators=(",", ":")),
    )
