"""Embedding-basierte Baseline (Baseline 2 für FF2) mit Sentence-Transformers."""

import time
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.models.company_profile import CompanyProfile
from src.models.tender import TenderNotice


class EmbeddingResult(BaseModel):
    """Strukturiertes Ergebnis der Embedding-Ähnlichkeitsbewertung je Ausschreibung."""

    tender_id: str
    similarity_score: float = Field(
        ..., description="Kosinus-Ähnlichkeit zwischen Unternehmensprofil und Ausschreibung"
    )
    predicted_relevant: bool = Field(
        ..., description="True, wenn similarity_score >= threshold"
    )
    threshold: float = Field(
        ..., description="Angewendeter Klassifikations-Schwellenwert"
    )
    execution_time_ms: float = Field(
        ..., description="Rechenzeit für Encoding und Ähnlichkeitsberechnung in ms"
    )


class EmbeddingBaseline:
    """Semantische Embedding-Baseline auf Basis mehrsprachiger Sentence-Transformers."""

    DEFAULT_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(
        self,
        profile: CompanyProfile,
        model_name: str = DEFAULT_MODEL_NAME,
        threshold: float = 0.55,
        max_passage_chars: int = 8000,
    ) -> None:
        """Initialisiert die Embedding-Baseline mit Profil, Modell und Schwellenwert."""
        self.profile = profile
        self.model_name = model_name
        self.threshold = threshold
        self.max_passage_chars = max_passage_chars
        self._model: Optional[SentenceTransformer] = None
        self._profile_embedding: Optional[np.ndarray] = None

    def _ensure_loaded(self) -> tuple[SentenceTransformer, np.ndarray]:
        """Lädt das Embedding-Modell und berechnet den Profil-Vektor einmalig."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        if self._profile_embedding is None:
            query_text = self.build_profile_query()
            self._profile_embedding = self._model.encode(
                query_text,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        return self._model, self._profile_embedding

    @property
    def _uses_e5_prefix(self) -> bool:
        """Aktiviert E5-Präfixe ('query: ' / 'passage: ') nur für E5-Modelle."""
        return "e5" in self.model_name.lower()

    def build_profile_query(self) -> str:
        """Verdichtet das Unternehmensprofil (bei E5-Modellen mit Präfix `'query: '`)."""
        parts: list[str] = [
            f"Unternehmen: {self.profile.company_name}",
            f"Leistungsprofil: {self.profile.description}",
        ]
        if self.profile.cpv_prefixes:
            parts.append(f"CPV-Präfixe: {', '.join(self.profile.cpv_prefixes)}")
        if self.profile.keywords_include:
            parts.append(
                f"Fachbegriffe und Gewerke: {', '.join(self.profile.keywords_include)}"
            )
        if self.profile.certifications_and_capabilities:
            parts.append(
                f"Zertifizierungen: {', '.join(self.profile.certifications_and_capabilities)}"
            )
        body = " | ".join(parts)
        return f"query: {body}" if self._uses_e5_prefix else body

    def build_tender_passage(
        self,
        tender: TenderNotice,
        include_pdf_text: bool = True,
    ) -> str:
        """Formatiert den Ausschreibungstext (bei E5-Modellen mit Präfix `'passage: '`)."""
        sections: list[str] = [f"Titel: {tender.title}"]
        if tender.cpv_codes:
            sections.append(f"CPV-Codes: {', '.join(tender.cpv_codes)}")
        if tender.description:
            sections.append(f"Beschreibung: {tender.description}")
        if include_pdf_text and tender.pdf_text:
            sections.append(f"PDF-Unterlagen: {tender.pdf_text}")

        combined = "\n".join(sections).strip()
        if self.max_passage_chars > 0 and len(combined) > self.max_passage_chars:
            combined = combined[: self.max_passage_chars].rstrip()
        return f"passage: {combined}" if self._uses_e5_prefix else combined

    def score_tender(
        self,
        tender: TenderNotice,
        threshold: Optional[float] = None,
        include_pdf_text: bool = True,
    ) -> EmbeddingResult:
        """Berechnet die Kosinus-Ähnlichkeit für eine einzelne Ausschreibung."""
        model, profile_emb = self._ensure_loaded()
        active_threshold = self.threshold if threshold is None else threshold

        start = time.perf_counter()
        passage_text = self.build_tender_passage(
            tender, include_pdf_text=include_pdf_text
        )
        tender_emb = model.encode(
            passage_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        similarity = float(np.dot(profile_emb, tender_emb))
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return EmbeddingResult(
            tender_id=tender.tender_id,
            similarity_score=round(similarity, 4),
            predicted_relevant=similarity >= active_threshold,
            threshold=active_threshold,
            execution_time_ms=elapsed_ms,
        )

    def score_batch(
        self,
        tenders: list[TenderNotice],
        threshold: Optional[float] = None,
        include_pdf_text: bool = True,
    ) -> list[EmbeddingResult]:
        """Bewertet eine Liste von Ausschreibungen nacheinander mit individuellem Timing."""
        self._ensure_loaded()
        return [
            self.score_tender(
                tender,
                threshold=threshold,
                include_pdf_text=include_pdf_text,
            )
            for tender in tenders
        ]

    @staticmethod
    def calibrate_threshold(
        scores: list[float],
        gold_labels: list[int],
        min_threshold: float = 0.50,
        max_threshold: float = 0.95,
        step: float = 0.01,
    ) -> tuple[float, float]:
        """Ermittelt den F1-optimalen Schwellenwert auf einem Validierungs-Split.

        Returns:
            Tupel `(best_threshold, best_f1)`.
        """
        if len(scores) != len(gold_labels) or not scores:
            raise ValueError(
                "'scores' und 'gold_labels' müssen gleich lang und nicht leer sein."
            )

        best_threshold = min_threshold
        best_f1 = -1.0

        candidates = np.arange(min_threshold, max_threshold + (step / 2.0), step)
        for cand in candidates:
            tp = sum(1 for s, y in zip(scores, gold_labels) if s >= cand and y == 1)
            fp = sum(1 for s, y in zip(scores, gold_labels) if s >= cand and y == 0)
            fn = sum(1 for s, y in zip(scores, gold_labels) if s < cand and y == 1)
            denom = 2 * tp + fp + fn
            score = (2.0 * tp / denom) if denom > 0 else 0.0
            if score > best_f1:
                best_f1 = score
                best_threshold = round(float(cand), 4)

        return best_threshold, round(best_f1, 4)
