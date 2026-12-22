"""SQLite-Datenhaltung für normalisierte Ausschreibungen (TenderNotice)."""

from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from src.models.tender import TenderNotice


class TenderDatabase:
    """Verwaltet die lokale SQLite-Datenbank für normalisierte Ausschreibungen."""

    DEFAULT_DB_PATH: Path = Path("data/processed/tenders.db")

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        """Initialisiert die Datenbankverbindung und legt die Tabelle bei Bedarf an."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Öffnet eine SQLite-Verbindung mit Row-Factory für dict-ähnlichen Zugriff."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Erstellt die Tabelle `tenders` inklusive sinnvoller Indizes, falls nicht vorhanden."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenders (
                    tender_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    source_notice_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    buyer_name TEXT,
                    city TEXT,
                    postal_code TEXT,
                    country_code TEXT,
                    cpv_codes TEXT NOT NULL,
                    publication_date TEXT,
                    deadline_date TEXT,
                    document_urls TEXT NOT NULL,
                    pdf_text TEXT,
                    filter_status TEXT NOT NULL DEFAULT 'pending',
                    filter_reason TEXT,
                    raw_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tenders_status ON tenders (filter_status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tenders_source ON tenders (source)"
            )

    def upsert_tenders(self, tenders: list[TenderNotice]) -> tuple[int, int]:
        """Fügt neue Ausschreibungen ein oder aktualisiert bestehende Metadaten.

        Bereits gesetzte `filter_status`-, `filter_reason`- oder `pdf_text`-Werte in der
        Datenbank werden beim Update nicht versehentlich mit Default-Werten überschrieben.

        Returns:
            Tupel `(neu_eingefuegt, aktualisiert)`.
        """
        if not tenders:
            return (0, 0)

        now_iso = datetime.now(timezone.utc).isoformat()
        inserted = 0
        updated = 0

        with self._connect() as conn:
            existing_ids = {
                row["tender_id"]
                for row in conn.execute("SELECT tender_id FROM tenders").fetchall()
            }

            for tender in tenders:
                is_existing = tender.tender_id in existing_ids
                params = {
                    "tender_id": tender.tender_id,
                    "source": tender.source,
                    "source_notice_id": tender.source_notice_id,
                    "title": tender.title,
                    "description": tender.description,
                    "buyer_name": tender.buyer_name,
                    "city": tender.city,
                    "postal_code": tender.postal_code,
                    "country_code": tender.country_code,
                    "cpv_codes": json.dumps(tender.cpv_codes, ensure_ascii=False),
                    "publication_date": (
                        tender.publication_date.isoformat()
                        if tender.publication_date is not None
                        else None
                    ),
                    "deadline_date": (
                        tender.deadline_date.isoformat()
                        if tender.deadline_date is not None
                        else None
                    ),
                    "document_urls": json.dumps(
                        tender.document_urls, ensure_ascii=False
                    ),
                    "pdf_text": tender.pdf_text,
                    "filter_status": tender.filter_status,
                    "filter_reason": tender.filter_reason,
                    "raw_json": tender.raw_json,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }

                conn.execute(
                    """
                    INSERT INTO tenders (
                        tender_id, source, source_notice_id, title, description,
                        buyer_name, city, postal_code, country_code, cpv_codes,
                        publication_date, deadline_date, document_urls, pdf_text,
                        filter_status, filter_reason, raw_json, created_at, updated_at
                    ) VALUES (
                        :tender_id, :source, :source_notice_id, :title, :description,
                        :buyer_name, :city, :postal_code, :country_code, :cpv_codes,
                        :publication_date, :deadline_date, :document_urls, :pdf_text,
                        :filter_status, :filter_reason, :raw_json, :created_at, :updated_at
                    )
                    ON CONFLICT(tender_id) DO UPDATE SET
                        title = excluded.title,
                        description = COALESCE(excluded.description, tenders.description),
                        buyer_name = COALESCE(excluded.buyer_name, tenders.buyer_name),
                        city = COALESCE(excluded.city, tenders.city),
                        postal_code = COALESCE(excluded.postal_code, tenders.postal_code),
                        country_code = COALESCE(excluded.country_code, tenders.country_code),
                        cpv_codes = excluded.cpv_codes,
                        publication_date = COALESCE(excluded.publication_date, tenders.publication_date),
                        deadline_date = COALESCE(excluded.deadline_date, tenders.deadline_date),
                        document_urls = excluded.document_urls,
                        pdf_text = COALESCE(excluded.pdf_text, tenders.pdf_text),
                        raw_json = excluded.raw_json,
                        updated_at = excluded.updated_at
                    """,
                    params,
                )

                if is_existing:
                    updated += 1
                else:
                    inserted += 1
                    existing_ids.add(tender.tender_id)

        return (inserted, updated)

    def update_pdf_text(self, tender_id: str, pdf_text: str | None) -> None:
        """Aktualisiert den extrahierten PDF-Volltext eines bestehenden Datensatzes."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tenders
                SET pdf_text = ?, updated_at = ?
                WHERE tender_id = ?
                """,
                (pdf_text, now_iso, tender_id),
            )

    def get_tenders_by_status(self, status: str = "pending") -> list[TenderNotice]:
        """Lädt alle Ausschreibungen mit dem angegebenen `filter_status`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tenders
                WHERE filter_status = ?
                ORDER BY publication_date DESC, tender_id ASC
                """,
                (status,),
            ).fetchall()

        return [self._row_to_tender(row) for row in rows]

    def count_by_source_and_status(self) -> dict[str, dict[str, int]]:
        """Gibt die Anzahl gespeicherter Ausschreibungen gruppiert nach Quelle und Status zurück."""
        counts: dict[str, dict[str, int]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, filter_status, COUNT(*) AS cnt
                FROM tenders
                GROUP BY source, filter_status
                ORDER BY source, filter_status
                """
            ).fetchall()

        for row in rows:
            source = str(row["source"])
            status = str(row["filter_status"])
            counts.setdefault(source, {})[status] = int(row["cnt"])
        return counts

    @staticmethod
    def _row_to_tender(row: sqlite3.Row) -> TenderNotice:
        """Rekonstruiert ein `TenderNotice`-Objekt aus einer SQLite-Tabellenzeile."""
        pub_raw = row["publication_date"]
        deadline_raw = row["deadline_date"]
        data: dict[str, Any] = {
            "tender_id": row["tender_id"],
            "source": row["source"],
            "source_notice_id": row["source_notice_id"],
            "title": row["title"],
            "description": row["description"],
            "buyer_name": row["buyer_name"],
            "city": row["city"],
            "postal_code": row["postal_code"],
            "country_code": row["country_code"],
            "cpv_codes": json.loads(row["cpv_codes"]),
            "publication_date": date.fromisoformat(pub_raw) if pub_raw else None,
            "deadline_date": (
                datetime.fromisoformat(deadline_raw) if deadline_raw else None
            ),
            "document_urls": json.loads(row["document_urls"]),
            "pdf_text": row["pdf_text"],
            "filter_status": row["filter_status"],
            "filter_reason": row["filter_reason"],
            "raw_json": row["raw_json"],
        }
        return TenderNotice.model_validate(data)
