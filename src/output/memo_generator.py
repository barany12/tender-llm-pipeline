"""Bid/No-Bid Entscheidungs-Memo-Generator (Stufe 4 der Pipeline-Architektur)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.filtering.rule_filter import RuleFilterResult
from src.models.scoring_result import ScoringResult
from src.models.tender import TenderNotice

DecisionRecommendation = Literal["BID", "PRÜFEN", "NO-BID"]

_PRIORITY_ORDER: dict[DecisionRecommendation, int] = {
    "BID": 0,
    "PRÜFEN": 1,
    "NO-BID": 2,
}

_AMPEL_BADGES: dict[DecisionRecommendation, str] = {
    "BID": "🟢 BID – Angebotsprüfung empfohlen",
    "PRÜFEN": "🟡 PRÜFEN – Manuelle Detailprüfung",
    "NO-BID": "🔴 NO-BID – Ausschluss",
}

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(tender_id: str) -> str:
    """Wandelt eine `tender_id` in einen dateisystemsicheren Dateinamen um."""
    return _UNSAFE_FILENAME_RE.sub("_", tender_id.strip()).strip("_") or "unknown"


def _escape_md_cell(value: str) -> str:
    """Bereinigt Zeilenumbrüche und Pipe-Zeichen für saubere Markdown-Tabellenzellen."""
    return " ".join(value.replace("|", "\\|").split())


def classify_recommendation(
    scoring_result: ScoringResult,
) -> tuple[DecisionRecommendation, str]:
    """Deterministische Ampel-Klassifikation auf Basis von `ScoringResult`."""
    assessment = scoring_result.assessment
    if not scoring_result.metadata.parse_success or assessment is None:
        return "NO-BID", "Ausschluss (Bewertung fehlgeschlagen)"

    if (
        assessment.is_relevant
        and not assessment.ko_triggered
        and assessment.relevance_score >= 70
    ):
        return "BID", "Angebotsprüfung empfohlen"

    if (
        assessment.is_relevant
        and not assessment.ko_triggered
        and 40 <= assessment.relevance_score < 70
    ):
        return "PRÜFEN", "Manuelle Detailprüfung"

    return "NO-BID", "Ausschluss"


class DecisionMemo(BaseModel):
    """Maschinenlesbares Entscheidungs-Memo (JSON-serialisierbar) für Stufe 4."""

    tender_id: str
    title: str
    buyer_name: str
    portal_label: Literal["TED", "ÖffentlicheVergabe"]
    recommendation: DecisionRecommendation
    recommendation_label: str
    relevance_score: int = Field(..., ge=0, le=100)
    is_relevant: bool
    ko_triggered: bool
    ko_reasons: list[str] = Field(default_factory=list)
    gewerk_kategorie: str
    cpv_codes: list[str] = Field(default_factory=list)
    ausfuehrungsort: str
    distance_km: Optional[float] = None
    angebotsfrist: str
    geschaetzter_umfang_oder_lose: str
    besondere_anforderungen: list[str] = Field(default_factory=list)
    reasoning: str
    next_steps: list[str] = Field(default_factory=list)
    context_source: str
    model_name: str
    model_class: Literal["closed_source", "open_source"]
    provider_label: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_eur: float
    parse_success: bool
    rule_warnings: list[str] = Field(default_factory=list)
    generated_at: str


class MemoGenerator:
    """Erzeugt strukturierte Bid/No-Bid-Entscheidungsmemos (Markdown & JSON) für KMU."""

    def generate_decision(
        self,
        tender: TenderNotice,
        rule_result: Optional[RuleFilterResult],
        scoring_result: ScoringResult,
        context_source: str = "Nur Bekanntmachungsmetadaten",
    ) -> DecisionMemo:
        """Erzeugt ein maschinenlesbares `DecisionMemo` aus den Ergebnissen der Stufen 1–3."""
        recommendation, rec_label = classify_recommendation(scoring_result)
        assessment = scoring_result.assessment
        meta = scoring_result.metadata

        portal_label: Literal["TED", "ÖffentlicheVergabe"] = (
            "TED" if tender.source == "ted" else "ÖffentlicheVergabe"
        )
        provider_label = (
            "Closed-Source (Cloud-API)"
            if meta.model_class == "closed_source"
            else "Open-Source (Lokal / Ollama)"
        )

        if assessment is not None:
            entities = assessment.extracted_entities
            relevance_score = assessment.relevance_score
            is_relevant = assessment.is_relevant
            ko_triggered = assessment.ko_triggered
            ko_reasons = list(assessment.ko_reasons)
            gewerk_kategorie = entities.gewerk_kategorie
            ausfuehrungsort = entities.ausfuehrungsort
            angebotsfrist = entities.angebotsfrist
            geschaetzter_umfang = entities.geschaetzter_umfang_oder_lose
            besondere_anforderungen = list(entities.besondere_anforderungen)
            reasoning = assessment.reasoning
        else:
            relevance_score = 0
            is_relevant = False
            ko_triggered = True
            ko_reasons = [
                f"LLM-Bewertung fehlgeschlagen: {meta.error_message or 'Unbekannter Fehler'}"
            ]
            gewerk_kategorie = "nicht angegeben"
            ausfuehrungsort = (
                " ".join(p for p in (tender.postal_code, tender.city) if p)
                or "nicht angegeben"
            )
            angebotsfrist = (
                tender.deadline_date.date().isoformat()
                if tender.deadline_date is not None
                else "nicht angegeben"
            )
            geschaetzter_umfang = "nicht angegeben"
            besondere_anforderungen = []
            reasoning = (
                "Für dieses Verfahren konnte keine valide strukturierte LLM-Bewertung "
                "erzeugt werden. Eine manuelle Prüfung der Rohdaten ist erforderlich."
            )

        if recommendation in ("BID", "PRÜFEN"):
            next_steps = [
                "Leistungsverzeichnis (LV) und GAEB-Dateien im Vergabeportal abrufen und fachlich prüfen.",
                "Interne Montage- und Bauleitungskapazitäten für den Ausführungszeitraum klären.",
                "Bieterfragen- und Angebotsfrist im Blick behalten sowie geforderte Eignungsnachweise/Zertifikate vorbereiten.",
            ]
        else:
            next_steps = [
                "Vorgang mit Verweis auf die dokumentierten Ausschlussgründe im Akquise-Archiv ablegen (keine weitere Kalkulation erforderlich)."
            ]

        return DecisionMemo(
            tender_id=tender.tender_id,
            title=tender.title,
            buyer_name=tender.buyer_name or "nicht angegeben",
            portal_label=portal_label,
            recommendation=recommendation,
            recommendation_label=rec_label,
            relevance_score=relevance_score,
            is_relevant=is_relevant,
            ko_triggered=ko_triggered,
            ko_reasons=ko_reasons,
            gewerk_kategorie=gewerk_kategorie,
            cpv_codes=list(tender.cpv_codes),
            ausfuehrungsort=ausfuehrungsort,
            distance_km=rule_result.distance_km if rule_result is not None else None,
            angebotsfrist=angebotsfrist,
            geschaetzter_umfang_oder_lose=geschaetzter_umfang,
            besondere_anforderungen=besondere_anforderungen,
            reasoning=reasoning,
            next_steps=next_steps,
            context_source=context_source,
            model_name=meta.model_name,
            model_class=meta.model_class,
            provider_label=provider_label,
            latency_ms=meta.latency_ms,
            prompt_tokens=meta.prompt_tokens,
            completion_tokens=meta.completion_tokens,
            total_tokens=meta.total_tokens,
            estimated_cost_eur=meta.estimated_cost_eur,
            parse_success=meta.parse_success,
            rule_warnings=list(rule_result.warnings) if rule_result is not None else [],
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    def render_markdown(self, memo: DecisionMemo) -> str:
        """Erzeugt ein kompaktes 5-Block-Management-Memo im Markdown-Format."""
        badge = _AMPEL_BADGES[memo.recommendation]
        ko_status = "⚠️ K.O.-Kriterium ausgelöst" if memo.ko_triggered else "✅ Kein K.O.-Kriterium verletzt"

        cpv_display = ", ".join(memo.cpv_codes) if memo.cpv_codes else "nicht angegeben"
        gewerk_cell = _escape_md_cell(f"{memo.gewerk_kategorie} (CPV: {cpv_display})")

        if memo.distance_km is not None:
            ort_cell = _escape_md_cell(
                f"{memo.ausfuehrungsort} ({memo.distance_km:.1f} km Luftlinie)"
            )
        else:
            ort_cell = _escape_md_cell(memo.ausfuehrungsort)

        anforderungen_cell = (
            _escape_md_cell("; ".join(memo.besondere_anforderungen))
            if memo.besondere_anforderungen
            else "keine explizit genannt"
        )

        if memo.ko_triggered and memo.ko_reasons:
            ko_lines = "\n".join(f"- ❌ {reason}" for reason in memo.ko_reasons)
        elif memo.ko_triggered:
            ko_lines = "- ❌ K.O.-Kriterium ausgelöst (kein Einzelgrund im Modell-Output benannt)."
        else:
            ko_lines = (
                "- ✅ Keine harten geografischen, terminlichen oder fachlichen "
                "Ausschlusskriterien verletzt."
            )

        if memo.rule_warnings:
            ko_lines += (
                f"\n- ℹ️ Hinweise aus Regel-Vorfilter: {', '.join(memo.rule_warnings)}"
            )

        steps_lines = "\n".join(f"- [ ] {step}" for step in memo.next_steps)

        return (
            f"# Bid/No-Bid Entscheidungs-Memo: {memo.title}\n\n"
            "## 1. Management-Header\n"
            f"- **Empfehlung:** {badge}\n"
            f"- **Relevanz-Score:** `{memo.relevance_score} / 100` (Fachlich relevant: `{'Ja' if memo.is_relevant else 'Nein'}`)\n"
            f"- **K.O.-Status:** {ko_status}\n"
            f"- **Vergabestelle:** {memo.buyer_name}\n"
            f"- **Tender-ID:** `{memo.tender_id}` | **Portal:** `{memo.portal_label}`\n\n"
            "## 2. Eckdaten & extrahierte Entitäten\n"
            "| Merkmal | Extrahierter Wert |\n"
            "| :--- | :--- |\n"
            f"| **Gewerk / CPV** | {gewerk_cell} |\n"
            f"| **Ausführungsort & Distanz** | {ort_cell} |\n"
            f"| **Angebotsfrist** | {_escape_md_cell(memo.angebotsfrist)} |\n"
            f"| **Geschätzter Umfang / Lose** | {_escape_md_cell(memo.geschaetzter_umfang_oder_lose)} |\n"
            f"| **Besondere Anforderungen / Zertifikate** | {anforderungen_cell} |\n\n"
            "## 3. K.O.- & Compliance-Check\n"
            f"{ko_lines}\n\n"
            "## 4. Fachliche Begründung & Nächste Schritte\n"
            f"{memo.reasoning}\n\n"
            "**Checkliste für die Kalkulation:**\n"
            f"{steps_lines}\n\n"
            "---\n\n"
            "## 5. Transparenz- & Audit-Fußzeile\n"
            f"- **Modell & Provider:** `{memo.model_name}` ({memo.provider_label})\n"
            f"- **Quellenbasis:** `{memo.context_source}`\n"
            f"- **Telemetrie:** Latenz `{memo.latency_ms:.1f} ms` | "
            f"Tokens `{memo.total_tokens}` (Prompt: `{memo.prompt_tokens}`, Completion: `{memo.completion_tokens}`) | "
            f"Geschätzte API-Kosten: `{memo.estimated_cost_eur:.6f} €`\n"
            f"- **Erstellt am (UTC):** `{memo.generated_at}`\n"
        )

    def generate_batch_report(
        self,
        items: Sequence[
            DecisionMemo
            | tuple[TenderNotice, Optional[RuleFilterResult], ScoringResult, str]
        ],
        output_dir: str | Path = Path("outputs/memos"),
    ) -> list[DecisionMemo]:
        """Sortiert alle Verfahren nach Priorität und exportiert Einzel-Memos, Summary & JSON."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        memos: list[DecisionMemo] = []
        for item in items:
            if isinstance(item, DecisionMemo):
                memos.append(item)
            else:
                tender, rule_res, scoring_res, context_source = item
                memos.append(
                    self.generate_decision(
                        tender=tender,
                        rule_result=rule_res,
                        scoring_result=scoring_res,
                        context_source=context_source,
                    )
                )

        memos.sort(
            key=lambda m: (
                _PRIORITY_ORDER[m.recommendation],
                -m.relevance_score,
                m.tender_id,
            )
        )

        # 1. Einzel-Memos (<tender_id>.md)
        for memo in memos:
            memo_file = out_path / f"{_sanitize_filename(memo.tender_id)}.md"
            memo_file.write_text(self.render_markdown(memo), encoding="utf-8")

        # 2. Gebündelter Summary-Report (summary_report.md)
        summary_md = self._render_summary_report(memos)
        (out_path / "summary_report.md").write_text(summary_md, encoding="utf-8")

        # 3. Maschinenlesbarer JSON-Export (batch_decisions.json)
        json_payload = [m.model_dump() for m in memos]
        (out_path / "batch_decisions.json").write_text(
            json.dumps(json_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return memos

    @staticmethod
    def _render_summary_report(memos: list[DecisionMemo]) -> str:
        """Erstellt den gebündelten Übersichtsbericht für alle bewerteten Kandidaten."""
        bid_cnt = sum(1 for m in memos if m.recommendation == "BID")
        pruefen_cnt = sum(1 for m in memos if m.recommendation == "PRÜFEN")
        nobid_cnt = sum(1 for m in memos if m.recommendation == "NO-BID")
        total_cost = sum(m.estimated_cost_eur for m in memos)
        total_tokens = sum(m.total_tokens for m in memos)
        avg_latency = (
            sum(m.latency_ms for m in memos) / len(memos) if memos else 0.0
        )

        lines: list[str] = [
            "# Bid/No-Bid Batch-Übersicht (Stufe 4)",
            "",
            f"- **Bewertete Kandidaten:** `{len(memos)}` "
            f"(🟢 BID: `{bid_cnt}` | 🟡 PRÜFEN: `{pruefen_cnt}` | 🔴 NO-BID: `{nobid_cnt}`)",
            f"- **Gesamtkosten:** `{total_cost:.6f} €` | **Gesamt-Tokens:** `{total_tokens}` | "
            f"**Ø Latenz:** `{avg_latency:.1f} ms`",
            "",
            "| Priorität | Empfehlung | Score | K.O. | Tender-ID | Titel | Distanz | Quellenbasis | Latenz / Kosten |",
            "| :-: | :--- | ---: | :-: | :--- | :--- | ---: | :--- | :--- |",
        ]

        for rank, m in enumerate(memos, start=1):
            dist_str = f"{m.distance_km:.1f} km" if m.distance_km is not None else "–"
            ko_str = "Ja" if m.ko_triggered else "Nein"
            short_title = _escape_md_cell(
                m.title[:65] + ("…" if len(m.title) > 65 else "")
            )
            lines.append(
                f"| {rank} | **{m.recommendation}** | `{m.relevance_score}` | {ko_str} | "
                f"`{m.tender_id}` | {short_title} | {dist_str} | "
                f"{_escape_md_cell(m.context_source)} | "
                f"`{m.latency_ms:.0f} ms` / `{m.estimated_cost_eur:.6f} €` |"
            )

        lines.append("")
        return "\n".join(lines)
