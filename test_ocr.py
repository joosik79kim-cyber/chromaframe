"""
Phase 2 Verification — Tests offline Korean News OCR (RapidOCR + outlets.json)
on synthetic Naver & Non-Naver Korean news article screenshots using Malgun Gothic.
"""

from __future__ import annotations

import os
import time

from PIL import Image, ImageDraw, ImageFont

from news_ocr import KoreanNewsOCR


def _load_korean_font(size: int):
    for path in (
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
    ):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_korean_article(is_naver: bool, outlet: str, headline: str) -> Image.Image:
    img = Image.new("RGB", (960, 720), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_small = _load_korean_font(16)
    f_med = _load_korean_font(22)
    f_big = _load_korean_font(34)

    if is_naver:
        draw.rectangle([0, 0, 960, 48], fill=(3, 199, 90))
        draw.text((20, 12), "NAVER 뉴스", fill=(255, 255, 255), font=f_med)
        draw.text((28, 72), outlet, fill=(20, 40, 120), font=f_med)
        draw.text((170, 76), "언론사 구독", fill=(100, 100, 100), font=f_small)
        draw.text((28, 125), headline, fill=(15, 15, 15), font=f_big)
        draw.text((28, 185), "입력 2026.12.13. 오전 09:30   기사원문", fill=(120, 120, 120), font=f_small)
    else:
        draw.rectangle([0, 0, 960, 56], fill=(24, 34, 56))
        draw.text((24, 14), outlet, fill=(255, 255, 255), font=f_med)
        draw.text((28, 92), headline, fill=(15, 15, 15), font=f_big)
        draw.text((28, 154), "2026-12-13 09:45  홍길동 기자", fill=(120, 120, 120), font=f_small)

    draw.line([(28, 220), (932, 220)], fill=(220, 220, 220), width=2)
    draw.text((28, 250), "국내 반도체 업계가 차세대 고대역폭메모리 생산 라인을 확대한다.", fill=(40, 40, 40), font=f_small)
    return img


def main():
    ocr = KoreanNewsOCR()

    # Case 1: Naver News
    img1 = make_korean_article(True, "한국경제", "삼성전자, 차세대 AI 반도체 양산 본격화")
    t0 = time.perf_counter()
    m1 = ocr.extract(img1)
    dt1 = time.perf_counter() - t0
    print(f"[Case 1 - Naver] ({dt1:.2f}s) -> {m1.formatted}")
    assert not m1.error, m1.error
    assert m1.is_naver is True, f"Expected Naver=True, got {m1}"
    assert m1.outlet == "한국경제", f"Expected outlet=한국경제, got {m1.outlet!r}"
    assert "삼성전자" in m1.title and "반도체" in m1.title, f"Unexpected title: {m1.title!r}"

    # Case 2: Non-Naver News
    img2 = make_korean_article(False, "매일경제", "글로벌 전기차 배터리 시장 내년 20% 성장 전망")
    t0 = time.perf_counter()
    m2 = ocr.extract(img2)
    dt2 = time.perf_counter() - t0
    print(f"[Case 2 - Non-Naver] ({dt2:.2f}s) -> {m2.formatted}")
    assert not m2.error, m2.error
    assert m2.is_naver is False, f"Expected Naver=False, got {m2}"
    assert m2.outlet == "매일경제", f"Expected outlet=매일경제, got {m2.outlet!r}"
    assert "전기차" in m2.title and "배터리" in m2.title, f"Unexpected title: {m2.title!r}"

    # Case 3: English News Article
    img3 = make_korean_article(False, "Reuters", "Samsung ramps up next-gen AI chip production in 2026")
    t0 = time.perf_counter()
    m3 = ocr.extract(img3)
    dt3 = time.perf_counter() - t0
    print(f"[Case 3 - English] ({dt3:.2f}s) -> {m3.formatted}")
    assert not m3.error, m3.error
    assert m3.is_naver is False
    assert m3.outlet == "Reuters", f"Expected outlet=Reuters, got {m3.outlet!r}"
    assert "Samsung" in m3.title and "2026" in m3.title, f"Unexpected title: {m3.title!r}"

    print("\nPhase 2 Korean + English News OCR verification PASSED!")


if __name__ == "__main__":
    main()
