"""
ChromaFrame Phase 2 — Offline Korean News Header OCR & Metadata Extractor

Uses RapidOCR (ONNX Runtime) with:
  - LangRec.KOREAN (PP-OCRv5 Korean recognition model)
  - Global.use_cls = False (prevents Chinese angle classifier from dropping upright Korean lines)
  - Top-35% header crop for sub-second execution
"""

from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

NAVER_UI_MARKERS = [
    "기사원문",
    "언론사 구독",
    "구독중",
    "요약봇",
    "본문 요약",
    "네이버 뉴스",
    "NAVER",
    "네이버",
    "응원하기",
    "기자 페이지",
    "언론사 홈",
]

NOISE_PATTERNS = [
    re.compile(r"^\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2}"),  # timestamps
    re.compile(r"^(입력|수정|등록|승인|발행)\s*\d"),
    re.compile(r"^(기사원문|언론사\s*구독|구독|구독중|요약봇|공유|인쇄|가|가\+|가\-|댓글|좋아요|추천)$"),
    re.compile(r"^(Published|Updated|Posted|By\s+[A-Z]|Subscribe|Sign\s*in|Log\s*in|Share|Save|Listen)\b", re.I),
    re.compile(r"^\d+\s*(min|minute|hour|hr)s?\s*(read|ago)", re.I),
    re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}", re.I),
    re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"),  # email
    re.compile(r"^https?://"),
]


@dataclass
class NewsMetadata:
    is_naver: bool = False
    outlet: str = ""
    title: str = ""
    raw_lines: List[str] = field(default_factory=list)
    error: str = ""

    @property
    def formatted(self) -> str:
        tag = "[네이버]" if self.is_naver else "[비네이버]"
        if self.outlet and self.title:
            return f"{tag} {self.outlet} / {self.title}"
        if self.title:
            return f"{tag} {self.title}"
        if self.outlet:
            return f"{tag} {self.outlet}"
        return tag


def load_outlet_dict(path: Optional[str] = None) -> Dict[str, List[str]]:
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outlets.json")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


class KoreanNewsOCR:
    def __init__(self, outlets_path: Optional[str] = None):
        self.outlets = load_outlet_dict(outlets_path)
        self._engine = None
        self._init_error = ""

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            self._engine = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.model_type": ModelType.MOBILE,
                    "Rec.lang_type": LangRec.KOREAN,
                }
            )
            return self._engine
        except Exception as e:
            self._init_error = str(e)
            return None

    def extract(self, img: Image.Image) -> NewsMetadata:
        engine = self._get_engine()
        if engine is None:
            return NewsMetadata(error=f"RapidOCR unavailable: {self._init_error}")

        rgb = img.convert("RGB")
        # Crop top 35% for tall full-article captures to keep OCR sub-second
        if rgb.height > 520:
            crop_h = max(320, int(rgb.height * 0.35))
            header_img = rgb.crop((0, 0, rgb.width, crop_h))
        else:
            header_img = rgb

        arr = np.asarray(header_img)
        result = engine(arr)

        # RapidOCR v3+ returns a RapidOCROutput object with .boxes, .txts, .scores
        boxes = getattr(result, "boxes", None)
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)

        if boxes is None or txts is None or len(txts) == 0:
            return NewsMetadata()

        items: List[Tuple[float, float, float, str]] = []  # (top_y, height, left_x, text)
        raw_lines: List[str] = []
        for idx, txt in enumerate(txts):
            clean = str(txt).strip()
            if not clean:
                continue
            if scores is not None and len(scores) > idx and float(scores[idx]) < 0.45:
                continue
            box = boxes[idx]
            ys = [float(p[1]) for p in box]
            xs = [float(p[0]) for p in box]
            top_y = min(ys)
            height = max(ys) - top_y
            left_x = min(xs)
            items.append((top_y, height, left_x, clean))
            raw_lines.append(clean)

        if not items:
            return NewsMetadata()

        # 1. Detect Naver News UI markers
        joined_all = " ".join(raw_lines)
        is_naver = any(marker in joined_all for marker in NAVER_UI_MARKERS)

        # 2. Match media outlet against dictionary (prefer lines near top)
        outlet = self._match_outlet(items)

        # 3. Extract headline (largest prominent non-noise text boxes, allowing 2-line headlines)
        title = self._extract_headline(items, outlet)

        return NewsMetadata(
            is_naver=is_naver,
            outlet=outlet,
            title=title,
            raw_lines=raw_lines,
        )

    def _match_outlet(self, items: List[Tuple[float, float, float, str]]) -> str:
        # Sort top-to-bottom
        ordered = sorted(items, key=lambda x: (x[0], x[2]))
        # Exact/substring pass first
        for _y, _h, _x, txt in ordered:
            t_low = txt.lower()
            for canonical, aliases in self.outlets.items():
                for alias in aliases:
                    if alias.lower() in t_low:
                        return canonical

        # Fuzzy pass on short top-area lines
        all_aliases: List[Tuple[str, str]] = []
        for canonical, aliases in self.outlets.items():
            for alias in aliases:
                all_aliases.append((alias, canonical))

        best_score = 0.0
        best_outlet = ""
        for _y, _h, _x, txt in ordered[:10]:
            if len(txt) > 20:
                continue
            for alias, canonical in all_aliases:
                ratio = difflib.SequenceMatcher(None, txt.lower(), alias.lower()).ratio()
                if ratio > best_score and ratio >= 0.78:
                    best_score = ratio
                    best_outlet = canonical
        return best_outlet

    def _is_noise(self, txt: str, matched_outlet: str) -> bool:
        if len(txt) <= 1:
            return True
        if matched_outlet and txt.strip() == matched_outlet:
            return True
        if any(m == txt.strip() for m in NAVER_UI_MARKERS):
            return True
        for pat in NOISE_PATTERNS:
            if pat.search(txt):
                return True
        return False

    def _extract_headline(self, items: List[Tuple[float, float, float, str]], outlet: str) -> str:
        candidates = [
            it for it in items
            if not self._is_noise(it[3], outlet) and len(it[3]) >= 4
        ]
        if not candidates:
            return ""

        # Headline usually has the largest bounding-box height (font size)
        max_h = max(it[1] for it in candidates)
        # Keep boxes at least 72% of the largest font height
        big = [it for it in candidates if it[1] >= max_h * 0.72]
        big.sort(key=lambda it: (it[0], it[2]))

        # Group contiguous headline lines (within 2.2x line height of the first headline line)
        headline_lines = [big[0]]
        for it in big[1:]:
            prev = headline_lines[-1]
            if (it[0] - prev[0]) <= max_h * 2.2:
                headline_lines.append(it)
            else:
                break

        return " ".join(it[3] for it in headline_lines).strip()
