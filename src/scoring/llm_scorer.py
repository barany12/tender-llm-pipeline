"""Modellagnostischer LLM-Scorer (Stufe 3) mit Closed-Source-Adapter (Google Gemini)."""

from abc import ABC, abstractmethod
from datetime import date
import os
import time
from typing import Literal, Optional

from dotenv import load_dotenv

from src.models.company_profile import CompanyProfile
from src.models.scoring_result import ScoringMetadata, ScoringResult, TenderAssessment
from src.models.tender import TenderNotice

# Dokumentierte Richtpreise in EUR pro 1 Mio. Token (Input, Output) für FF3-Kostenanalyse
# Basis Flash-Lite-Tier: $0.10/1M Input, $0.40/1M Output (≈ 0.092 / 0.368 EUR bei 1 USD ≈ 0.92 EUR)
MODEL_PRICING_EUR_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.092, 0.368),
    "gemini-2.5-flash": (0.276, 2.300),
    "gemini-2.5-flash-lite": (0.092, 0.368),
    "gemini-2.5-pro": (1.150, 9.200),
}

SYSTEM_PROMPT: str = (
    "Du bist ein präziser Vergabe- und Kalkulationsanalyst für kleine und mittlere "
    "Bauunternehmen (KMU) in Deutschland. Deine Aufgabe ist die sachliche, streng "
    "texttreue Bewertung öffentlicher Bauausschreibungen gegen ein hinterlegtes "
    "Unternehmensprofil.\n\n"
    "VERBINDLICHE REGELN FÜR TEXTTREUE (FAITHFULNESS) & TRENNUNG VON RELEVANZ UND K.O.:\n"
    "1. Verwende AUSSCHLIESSLICH Fakten, Orte, Fristen, Lose, Beträge und Anforderungen, "
    "die explizit im bereitgestellten Ausschreibungskontext stehen.\n"
    "2. Erfinde NIEMALS Daten hinzu. Wenn eine Information (z. B. Ausführungsort, "
    "Angebotsfrist oder Leistungsumfang) nicht im Kontext steht, trage exakt "
    "'nicht angegeben' ein.\n"
    "3. STRIKTE TRENNUNGSREGEL für `is_relevant` und `relevance_score` (0–100): "
    "Bewerte hier AUSSCHLIESSLICH die fachlich-inhaltliche Passung der ausgeschriebenen "
    "Bauleistung zum Gewerk und Leistungsprofil des Unternehmens – VÖLLIG UNABHÄNGIG von "
    "Entfernung, Standort, Bundesland oder Angebotsfrist. Ein fachlich passendes "
    "Elektro-Projekt in 200 km Entfernung MUSS daher `is_relevant: true` und einen hohen "
    "`relevance_score` (z. B. 80–95) erhalten!\n"
    "4. STRIKTE K.O.-REGEL für `ko_triggered` und `ko_reasons`: Geografische "
    "Ausschlussgründe (z. B. Ausführungsort außerhalb von `max_radius_km`), terminliche "
    "K.O.-Kriterien (abgelaufene oder zu knappe Angebotsfrist bzw. Leistungszeitraum "
    "offensichtlich bereits in der Vergangenheit relativ zum angegebenen Stichtagsdatum "
    "`heute`) sowie formale/fachliche Ausschlusskriterien (z. B. Mindestanforderungen, "
    "Höchstspannung > 30 kV, Generalunternehmer-Gesamtvergabe oder Blacklist-Begriffe) "
    "gehören AUSSCHLIESSLICH in `ko_triggered` und `ko_reasons` – selbst dann, wenn "
    "`is_relevant: true` und `relevance_score` hoch ist.\n"
    "5. DISTANZ- & DATUMS-GROUNDING: Wenn im Kontext eine berechnete Luftliniendistanz "
    "(Stufe 2A) angegeben ist, verwende EXAKT diese Kilometerzahl für Radius-Prüfung und "
    "`reasoning` – schätze niemals eine abweichende Distanz aus Weltwissen. Vergleiche "
    "alle Fristen und Ausführungszeiträume strikt mit dem angegebenen Stichtagsdatum `heute`.\n"
    "6. Formuliere `reasoning` auf Deutsch in 2 bis 4 präzisen, nachvollziehbaren Sätzen "
    "für eine Bid/No-Bid-Entscheidung und benenne dabei stets beide Ebenen: zuerst die "
    "fachlich-inhaltliche Passung, danach ggf. den konkreten K.O.-Grund.\n"
    "7. Antworte ausschließlich als valides JSON entsprechend dem vorgegebenen Schema."
)


class BaseLLMProvider(ABC):
    """Abstrakte Schnittstelle für austauschbare LLM-Provider (Closed-Source & Open-Source)."""

    model_name: str
    model_class: Literal["closed_source", "open_source"]

    @abstractmethod
    def generate_assessment(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[Optional[TenderAssessment], ScoringMetadata]:
        """Führt einen strukturierten LLM-Aufruf aus und liefert Bewertung + Telemetrie."""


class GeminiProvider(BaseLLMProvider):
    """Closed-Source-Provider über das offizielle Google `google-genai` SDK."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 3,
    ) -> None:
        """Initialisiert den Gemini-Client und lädt bei Bedarf `GEMINI_API_KEY` aus `.env`."""
        load_dotenv()
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "dein_key_hier":
            raise ValueError(
                "GEMINI_API_KEY fehlt oder enthält noch den Platzhalter in .env."
            )

        from google import genai

        self.model_name = model_name
        self.model_class = "closed_source"
        self.temperature = temperature
        self.max_retries = max_retries
        self._client = genai.Client(api_key=resolved_key)

    def _estimate_cost_eur(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Berechnet die geschätzten API-Kosten in EUR anhand der dokumentierten Token-Preise."""
        in_price, out_price = MODEL_PRICING_EUR_PER_1M.get(self.model_name, (0.0, 0.0))
        cost = (prompt_tokens / 1_000_000.0) * in_price + (
            completion_tokens / 1_000_000.0
        ) * out_price
        return round(cost, 6)

    def generate_assessment(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[Optional[TenderAssessment], ScoringMetadata]:
        """Ruft die Gemini API mit Structured Outputs (`TenderAssessment`) und Retry bei 429/503 auf."""
        from google.genai import types

        start = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=self.temperature,
                        response_mime_type="application/json",
                        response_schema=TenderAssessment,
                    ),
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                    completion_tokens = int(
                        getattr(usage, "candidates_token_count", 0) or 0
                    )
                    total_tokens = int(
                        getattr(usage, "total_token_count", 0)
                        or (prompt_tokens + completion_tokens)
                    )

                raw_text = (response.text or "").strip()
                assessment = TenderAssessment.model_validate_json(raw_text)
                metadata = ScoringMetadata(
                    model_name=self.model_name,
                    model_class=self.model_class,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    estimated_cost_eur=self._estimate_cost_eur(
                        prompt_tokens, completion_tokens
                    ),
                    parse_success=True,
                )
                return assessment, metadata

            except Exception as exc:
                last_exc = exc
                err_text = str(exc)
                is_transient = ("503" in err_text) or ("429" in err_text) or ("UNAVAILABLE" in err_text)
                if is_transient and attempt < self.max_retries:
                    time.sleep(2.0 * (2**attempt))
                    continue
                break

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        metadata = ScoringMetadata(
            model_name=self.model_name,
            model_class=self.model_class,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            estimated_cost_eur=self._estimate_cost_eur(
                prompt_tokens, completion_tokens
            ),
            parse_success=False,
            error_message=str(last_exc) if last_exc else "Unbekannter Fehler",
        )
        return None, metadata


class OllamaProvider(BaseLLMProvider):
    """Open-Source-Provider über lokales Ollama (`http://localhost:11434`)."""

    def __init__(
        self,
        model_name: str = "qwen2.5:7b",
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        num_ctx: int = 8192,
    ) -> None:
        """Initialisiert den lokalen Ollama-Client inkl. Fallback auf das erste verfügbare Modell."""
        import ollama

        self.host = host
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.model_class = "open_source"
        self._client = ollama.Client(host=host)
        self.model_name = self._resolve_model_name(model_name)

    def _resolve_model_name(self, requested: str) -> str:
        """Prüft `ollama.list()` und fällt bei Abweichung auf das erste lokale Modell zurück."""
        try:
            listing = self._client.list()
            models = getattr(listing, "models", None) or (
                listing.get("models", []) if isinstance(listing, dict) else []
            )
            available: list[str] = []
            for entry in models:
                name = getattr(entry, "model", None) or (
                    entry.get("model") or entry.get("name")
                    if isinstance(entry, dict)
                    else None
                )
                if name:
                    available.append(str(name))
            if requested in available:
                return requested
            if f"{requested}:latest" in available:
                return f"{requested}:latest"
            if available:
                return available[0]
        except Exception:
            pass
        return requested

    def generate_assessment(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[Optional[TenderAssessment], ScoringMetadata]:
        """Ruft Ollama mit JSON-Schema-Constraint (`TenderAssessment`) auf."""
        start = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        try:
            response = self._client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=TenderAssessment.model_json_schema(),
                options={
                    "temperature": self.temperature,
                    "num_ctx": self.num_ctx,
                },
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            prompt_tokens = int(
                getattr(response, "prompt_eval_count", None)
                or (
                    response.get("prompt_eval_count", 0)
                    if isinstance(response, dict)
                    else 0
                )
                or 0
            )
            completion_tokens = int(
                getattr(response, "eval_count", None)
                or (response.get("eval_count", 0) if isinstance(response, dict) else 0)
                or 0
            )
            total_tokens = prompt_tokens + completion_tokens

            message = getattr(response, "message", None) or (
                response.get("message", {}) if isinstance(response, dict) else {}
            )
            raw_text = (
                getattr(message, "content", None)
                or (message.get("content", "") if isinstance(message, dict) else "")
                or ""
            ).strip()

            assessment = TenderAssessment.model_validate_json(raw_text)
            metadata = ScoringMetadata(
                model_name=self.model_name,
                model_class=self.model_class,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                estimated_cost_eur=0.0,
                parse_success=True,
            )
            return assessment, metadata

        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            metadata = ScoringMetadata(
                model_name=self.model_name,
                model_class=self.model_class,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                estimated_cost_eur=0.0,
                parse_success=False,
                error_message=str(exc),
            )
            return None, metadata


class LLMScorer:
    """Modellagnostischer Scorer für einheitliche Zero-Shot-Bewertung über beliebige Provider."""

    def __init__(
        self,
        profile: CompanyProfile,
        provider: BaseLLMProvider,
        max_pdf_chars: int = 12000,
        reference_date: Optional[date] = None,
    ) -> None:
        """Initialisiert den Scorer mit Unternehmensprofil, Provider und Stichtagsdatum."""
        self.profile = profile
        self.provider = provider
        self.max_pdf_chars = max_pdf_chars
        self.reference_date = reference_date or date.today()

    def build_user_prompt(
        self,
        tender: TenderNotice,
        include_pdf_text: bool = True,
        distance_km: Optional[float] = None,
    ) -> str:
        """Erstellt den einheitlichen Zero-Shot-Prompt inkl. Datums- & Distanz-Grounding."""
        loc = self.profile.location
        radius_info = (
            "bundesweit (kein Radiuslimit)"
            if loc.nationwide
            else f"maximal {loc.max_radius_km} km um {loc.postal_code} {loc.city}"
        )

        ko_block = (
            "\n".join(f"- {item}" for item in self.profile.ko_criteria)
            if self.profile.ko_criteria
            else "- Keine speziellen K.O.-Kriterien hinterlegt"
        )
        cert_block = (
            ", ".join(self.profile.certifications_and_capabilities)
            if self.profile.certifications_and_capabilities
            else "nicht angegeben"
        )

        tender_location = " ".join(
            part
            for part in (tender.postal_code, tender.city, tender.country_code)
            if part
        ) or "nicht angegeben"
        distance_line = (
            f"- Berechnete Luftliniendistanz zum Firmensitz (Stufe 2A): {distance_km:.1f} km\n"
            if distance_km is not None
            else ""
        )
        deadline_str = (
            tender.deadline_date.isoformat()
            if tender.deadline_date is not None
            else "nicht angegeben"
        )
        cpv_str = ", ".join(tender.cpv_codes) if tender.cpv_codes else "nicht angegeben"
        description_str = (tender.description or "").strip() or "nicht angegeben"

        pdf_section = ""
        if include_pdf_text and tender.pdf_text:
            clipped_pdf = tender.pdf_text[: self.max_pdf_chars].strip()
            pdf_section = f"\n\n### Ergänzender Text aus PDF-Vergabeunterlagen\n{clipped_pdf}"

        return (
            "## 0. Bewertungskontext\n"
            f"- Aktuelles Stichtagsdatum (heute): {self.reference_date.isoformat()}\n\n"
            "## 1. Unternehmensprofil (Zielbetrieb)\n"
            f"- Unternehmen: {self.profile.company_name}\n"
            f"- Standort & Einsatzradius: {loc.postal_code} {loc.city} ({radius_info})\n"
            f"- Ziel-CPV-Präfixe: {', '.join(self.profile.cpv_prefixes)}\n"
            f"- Leistungsprofil: {self.profile.description}\n"
            f"- Zertifizierungen & Fähigkeiten: {cert_block}\n"
            f"- Mindestrestlaufzeit bis Angebotsabgabe: {self.profile.min_days_until_deadline} Tage\n"
            f"- Ausschluss- / K.O.-Kriterien:\n{ko_block}\n\n"
            "## 2. Zu bewertende öffentliche Ausschreibung\n"
            f"- Tender-ID: {tender.tender_id}\n"
            f"- Quelle: {tender.source}\n"
            f"- Titel: {tender.title}\n"
            f"- Auftraggeber: {tender.buyer_name or 'nicht angegeben'}\n"
            f"- Ort / Region (Metadaten): {tender_location}\n"
            f"{distance_line}"
            f"- CPV-Codes: {cpv_str}\n"
            f"- Angebotsfrist (Metadaten): {deadline_str}\n\n"
            f"### Bekanntmachungsbeschreibung\n{description_str}"
            f"{pdf_section}\n\n"
            "## 3. Aufgabe\n"
            "Bewerte diese Ausschreibung streng texttreu gegen das Unternehmensprofil und "
            "liefere das Ergebnis exakt im vorgegebenen JSON-Schema."
        )

    def score_tender(
        self,
        tender: TenderNotice,
        include_pdf_text: bool = True,
        distance_km: Optional[float] = None,
    ) -> ScoringResult:
        """Bewertet eine einzelne Ausschreibung und liefert Bewertung samt Telemetrie."""
        user_prompt = self.build_user_prompt(
            tender,
            include_pdf_text=include_pdf_text,
            distance_km=distance_km,
        )
        assessment, metadata = self.provider.generate_assessment(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        return ScoringResult(
            tender_id=tender.tender_id,
            assessment=assessment,
            metadata=metadata,
        )

    def score_batch(
        self,
        tenders: list[TenderNotice],
        include_pdf_text: bool = True,
        distances_by_id: Optional[dict[str, Optional[float]]] = None,
    ) -> list[ScoringResult]:
        """Bewertet eine Liste von Ausschreibungen sequentiell über den konfigurierten Provider."""
        dist_map = distances_by_id or {}
        return [
            self.score_tender(
                tender,
                include_pdf_text=include_pdf_text,
                distance_km=dist_map.get(tender.tender_id),
            )
            for tender in tenders
        ]
