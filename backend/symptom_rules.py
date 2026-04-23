import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_PATH = BASE_DIR / "data" / "symptom_knowledge.json"


def _normalize_text(text: str) -> str:
    lowered = (text or "").lower().strip()
    lowered = re.sub(r"[^a-z0-9\s-]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


@lru_cache(maxsize=1)
def _load_knowledge() -> dict:
    if not KNOWLEDGE_PATH.exists():
        return {"conditions": [], "healthy_keywords": [], "crop_keywords": {}}
    return json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))


def _score_condition(text: str, tokens: set, condition: dict, crop_hint: str | None) -> tuple[int, List[str]]:
    score = 0
    matches: List[str] = []

    for phrase in condition.get("symptoms", []):
        phrase_norm = _normalize_text(phrase)
        if not phrase_norm:
            continue

        if " " in phrase_norm:
            if phrase_norm in text:
                score += max(2, len(phrase_norm.split()))
                matches.append(phrase_norm)
        elif phrase_norm in tokens:
            score += 2
            matches.append(phrase_norm)

    if crop_hint and crop_hint in condition.get("plants", []):
        score += 1

    return score, matches


def score_symptoms(description: str) -> List[Tuple[str, int]]:
    knowledge = _load_knowledge()
    text = _normalize_text(description)
    tokens = set(text.split()) if text else set()

    crop_hint = None
    for crop, aliases in knowledge.get("crop_keywords", {}).items():
        if any(_normalize_text(alias) in text for alias in aliases):
            crop_hint = crop
            break

    scores: Dict[str, int] = defaultdict(int)
    for condition in knowledge.get("conditions", []):
        label = condition.get("label")
        if not label:
            continue
        score, _ = _score_condition(text, tokens, condition, crop_hint)
        if score > 0:
            scores[label] = score

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def top_symptom_prediction(description: str) -> dict:
    knowledge = _load_knowledge()
    text = _normalize_text(description)
    tokens = set(text.split()) if text else set()

    if not text:
        return {
            "label": "unknown",
            "score": 0,
            "notes": "No symptom description provided.",
            "likely_plants": [],
            "matched_keywords": [],
            "top_candidates": [],
        }

    healthy_hits = [
        keyword
        for keyword in knowledge.get("healthy_keywords", [])
        if _normalize_text(keyword) in text
    ]

    crop_hint = None
    for crop, aliases in knowledge.get("crop_keywords", {}).items():
        if any(_normalize_text(alias) in text for alias in aliases):
            crop_hint = crop
            break

    candidates: List[dict] = []
    for condition in knowledge.get("conditions", []):
        label = condition.get("label")
        if not label:
            continue

        score, matches = _score_condition(text, tokens, condition, crop_hint)
        if score <= 0:
            continue

        candidates.append(
            {
                "label": label,
                "score": score,
                "matched_keywords": sorted(set(matches))[:6],
                "likely_plants": condition.get("plants", []),
                "notes": condition.get("notes", ""),
            }
        )

    candidates.sort(key=lambda item: item["score"], reverse=True)

    if healthy_hits and not candidates:
        return {
            "label": "healthy",
            "score": len(healthy_hits),
            "notes": "Symptoms indicate likely healthy foliage.",
            "likely_plants": [crop_hint] if crop_hint else [],
            "matched_keywords": healthy_hits[:6],
            "top_candidates": [],
        }

    if not candidates or candidates[0]["score"] < 2:
        return {
            "label": "unknown",
            "score": 0,
            "notes": "No strong disease pattern matched. Add more symptom details.",
            "likely_plants": [crop_hint] if crop_hint else [],
            "matched_keywords": [],
            "top_candidates": candidates[:3],
        }

    top = candidates[0]
    top_candidates = [
        {
            "label": c["label"],
            "score": c["score"],
            "matched_keywords": c["matched_keywords"],
            "likely_plants": c["likely_plants"],
            "notes": c["notes"],
        }
        for c in candidates[:3]
    ]

    return {
        "label": top["label"],
        "score": top["score"],
        "matched_keywords": top["matched_keywords"],
        "likely_plants": top["likely_plants"],
        "notes": top["notes"],
        "top_candidates": top_candidates,
    }
