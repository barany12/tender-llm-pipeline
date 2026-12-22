"""Hybrid-PDF-Downloader und Textextraktor (Stufe 2B, strikt Lazy-Download)."""

import logging
from pathlib import Path
import re
from typing import Literal, Optional

from pydantic import BaseModel
import pymupdf as fitz
import requests

from src.filtering.rule_filter import RuleFilterResult
from src.models.tender import TenderNotice
from src.storage.database import TenderDatabase

logger = logging.getLogger(__name__)

_UNSAFE_PATH_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")

PdfStatus = Literal[
    "extracted",
    "login_wall_or_html",
    "no_pdf_url",
    "extraction_error",
]


class PdfExtractionResult(BaseModel):
    """Strukturiertes Protokoll der hybriden PDF-Verarbeitung je Ausschreibung."""

    tender_id: str
    status: PdfStatus
    source_type: Literal["local", "online", "none"] = "none"
    num_files: int = 0
    num_pages: int = 0
    extracted_chars: int = 0
    truncated: bool = False
    detail: Optional[str] = None


def _sanitize_tender_id(tender_id: str) -> str:
    """Wandelt eine `tender_id` in einen sicheren Ordnernamen um."""
    return _UNSAFE_PATH_CHARS_RE.sub("_", tender_id.strip()).strip("_") or "unknown"


class PdfExtractor:
    """Lädt frei zugängliche PDF-Unterlagen (Lazy) und extrahiert Volltexte via PyMuPDF."""

    def __init__(
        self,
        pdf_dir: str | Path = "data/pdfs",
        timeout_seconds: int = 30,
        max_chars: int = 25000,
        user_agent: str = "kmu-tender-pipeline-iwi-luh/1.0 (Research Prototype)",
    ) -> None:
        """Initialisiert den PDF-Extraktor mit Zielordner, Timeout und Zeichenlimit."""
        self.pdf_dir = Path(pdf_dir)
        self.timeout_seconds = timeout_seconds
        self.max_chars = max_chars
        self.user_agent = user_agent

    def extract_text_from_pdf(self, pdf_path: str | Path) -> str:
        """Extrahiert und bereinigt den Volltext aller Seiten einer lokalen PDF-Datei."""
        text, _ = self._extract_text_and_pages(pdf_path)
        return text

    def _extract_text_and_pages(self, pdf_path: str | Path) -> tuple[str, int]:
        """Extrahiert Seitenanzahl und bereinigten Text einer lokalen PDF-Datei."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF-Datei nicht gefunden: {path}")

        page_blocks: list[str] = []
        with fitz.open(path) as doc:
            if doc.is_encrypted:
                raise ValueError(f"PDF ist verschlüsselt und nicht lesbar: {path.name}")
            num_pages = len(doc)
            for page_number, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned_lines = [line.rstrip() for line in raw_text.splitlines()]
                page_text = "\n".join(cleaned_lines).strip()
                page_text = _EXCESS_BLANK_LINES_RE.sub("\n\n", page_text)
                if page_text:
                    page_blocks.append(f"[Seite {page_number}]\n{page_text}")

        return "\n\n".join(page_blocks).strip(), num_pages

    def _download_pdf_if_accessible(
        self, url: str, target_path: Path
    ) -> tuple[bool, PdfStatus, str]:
        """Lädt eine URL nur dann herunter, wenn tatsächlich ein offenes PDF zurückkommt."""
        headers = {
            "Accept": "application/pdf, */*;q=0.8",
            "User-Agent": self.user_agent,
        }
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=self.timeout_seconds,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            logger.warning("PDF-Download fehlgeschlagen für %s: %s", url, exc)
            return False, "extraction_error", f"Netzwerkfehler: {exc}"

        if response.status_code in (401, 403, 418, 429):
            logger.info(
                "Portal-/Login-Schutz erkannt (HTTP %s): %s",
                response.status_code,
                url,
            )
            return (
                False,
                "login_wall_or_html",
                f"HTTP {response.status_code} (Login-Wall/Bot-Schutz)",
            )

        if not response.ok:
            logger.info("PDF-URL übersprungen (HTTP %s): %s", response.status_code, url)
            return False, "extraction_error", f"HTTP {response.status_code}"

        content_type = response.headers.get("Content-Type", "").lower()
        content = response.content
        is_pdf_bytes = content.startswith(b"%PDF") or (
            ("application/pdf" in content_type or url.lower().endswith(".pdf"))
            and b"%PDF" in content[:1024]
        )
        if not is_pdf_bytes:
            logger.info(
                "Kein direktes PDF (Content-Type='%s', vermutlich HTML/Login-Wall) – übersprungen: %s",
                content_type or "unbekannt",
                url,
            )
            return (
                False,
                "login_wall_or_html",
                f"Kein PDF (Content-Type: {content_type or 'unbekannt'})",
            )

        target_path.write_bytes(content)
        return True, "extracted", "OK"

    def process_tender_with_result(
        self, tender: TenderNotice
    ) -> tuple[TenderNotice, PdfExtractionResult]:
        """Verarbeitet lokale oder offene Online-PDFs und liefert ein strukturiertes Protokoll."""
        tender_dir = self.pdf_dir / _sanitize_tender_id(tender.tender_id)
        local_pdfs = sorted(tender_dir.glob("*.pdf")) if tender_dir.is_dir() else []

        source_type: Literal["local", "online", "none"] = "none"
        pdf_files: list[Path] = []
        last_status: PdfStatus = "no_pdf_url"
        last_detail: Optional[str] = None

        if local_pdfs:
            pdf_files = local_pdfs
            source_type = "local"
        elif tender.document_urls:
            tender_dir.mkdir(parents=True, exist_ok=True)
            saw_login_wall = False
            saw_error = False
            details: list[str] = []
            for idx, url in enumerate(tender.document_urls, start=1):
                target_path = tender_dir / f"doc_{idx:02d}.pdf"
                ok, dl_status, dl_detail = self._download_pdf_if_accessible(
                    url, target_path
                )
                if ok:
                    pdf_files.append(target_path)
                else:
                    details.append(dl_detail)
                    if dl_status == "login_wall_or_html":
                        saw_login_wall = True
                    else:
                        saw_error = True
            if pdf_files:
                source_type = "online"
            else:
                last_status = (
                    "login_wall_or_html"
                    if saw_login_wall
                    else ("extraction_error" if saw_error else "no_pdf_url")
                )
                last_detail = "; ".join(details[:2]) if details else None
        else:
            last_status = "no_pdf_url"
            last_detail = "Keine Dokument-URLs vorhanden (Fallback auf Bekanntmachungstext)"

        if not pdf_files:
            tender.pdf_text = None
            return tender, PdfExtractionResult(
                tender_id=tender.tender_id,
                status=last_status,
                source_type="none",
                detail=last_detail,
            )

        extracted_sections: list[str] = []
        total_pages = 0
        extraction_errors: list[str] = []

        for pdf_file in pdf_files:
            try:
                text, num_pages = self._extract_text_and_pages(pdf_file)
                total_pages += num_pages
            except Exception as exc:
                logger.warning(
                    "PDF-Textextraktion fehlgeschlagen für %s: %s", pdf_file, exc
                )
                extraction_errors.append(str(exc))
                continue
            if text:
                if len(pdf_files) > 1:
                    extracted_sections.append(
                        f"--- Dokument: {pdf_file.name} ---\n{text}"
                    )
                else:
                    extracted_sections.append(text)

        combined_text = "\n\n".join(extracted_sections).strip()
        if not combined_text:
            tender.pdf_text = None
            detail = (
                "; ".join(extraction_errors[:2])
                if extraction_errors
                else "PDF enthielt keinen extrahierbaren Text (z. B. reiner Scan)"
            )
            return tender, PdfExtractionResult(
                tender_id=tender.tender_id,
                status="extraction_error",
                source_type=source_type,
                num_files=len(pdf_files),
                num_pages=total_pages,
                detail=detail,
            )

        truncated = False
        if self.max_chars > 0 and len(combined_text) > self.max_chars:
            combined_text = (
                combined_text[: self.max_chars].rstrip()
                + f"\n\n[... Text bei {self.max_chars} Zeichen gegen Context-Overflow gekürzt ...]"
            )
            truncated = True

        tender.pdf_text = combined_text
        return tender, PdfExtractionResult(
            tender_id=tender.tender_id,
            status="extracted",
            source_type=source_type,
            num_files=len(pdf_files),
            num_pages=total_pages,
            extracted_chars=len(combined_text),
            truncated=truncated,
        )

    def process_tender(self, tender: TenderNotice) -> TenderNotice:
        """Verarbeitet lokale oder frei zugängliche Online-PDFs einer Ausschreibung."""
        updated_tender, _ = self.process_tender_with_result(tender)
        return updated_tender

    def process_batch(
        self,
        tenders: list[TenderNotice],
        db: Optional[TenderDatabase] = None,
    ) -> list[TenderNotice]:
        """Verarbeitet eine Liste explizit übergebener Ausschreibungen (z. B. nach Vorfilter)."""
        processed: list[TenderNotice] = []
        for tender in tenders:
            updated_tender = self.process_tender(tender)
            if db is not None:
                db.update_pdf_text(updated_tender.tender_id, updated_tender.pdf_text)
            processed.append(updated_tender)
        return processed

    def process_qualified_tenders(
        self,
        tenders: list[TenderNotice],
        filter_results: dict[str, RuleFilterResult] | list[RuleFilterResult],
        db: Optional[TenderDatabase] = None,
    ) -> list[PdfExtractionResult]:
        """Erzwingt das Lazy-Download-Prinzip: verarbeitet NUR `passed == True`-Kandidaten."""
        if isinstance(filter_results, list):
            result_map = {r.tender_id: r for r in filter_results}
        else:
            result_map = filter_results

        protocols: list[PdfExtractionResult] = []
        for tender in tenders:
            res = result_map.get(tender.tender_id)
            if res is None or not res.passed:
                continue
            updated_tender, protocol = self.process_tender_with_result(tender)
            if db is not None:
                db.update_pdf_text(updated_tender.tender_id, updated_tender.pdf_text)
            protocols.append(protocol)
        return protocols
