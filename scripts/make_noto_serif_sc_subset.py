#!/usr/bin/env python3
"""Download a UI-vocabulary subset of Noto Serif SC (OFL-1.1) as a local WOFF2.

The full CJK font is ~68 MB; this script collects the Chinese glyphs used in the
workbench UI and asks Google Fonts for a single weight-600 subset, storing it
under frontend/public/fonts for offline builds (~140 KB).
"""
from __future__ import annotations

import glob
import os
import re
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "frontend", "public", "fonts", "noto-serif-sc-ui.woff2")
LICENSE_OUT = os.path.join(ROOT, "frontend", "public", "fonts", "OFL-NotoSerifSC.txt")


def main() -> None:
    chars: set[str] = set()
    patterns = [
        "frontend/src/**/*.tsx",
        "frontend/src/**/*.ts",
        ".workbuddy-ai/design-preview/*.html",
    ]
    for pattern in patterns:
        for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            with open(path, encoding="utf-8") as fh:
                chars.update(re.findall(r"[\u3400-\u9fff]", fh.read()))
    text = "".join(sorted(chars))
    url = (
        "https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600&text="
        + urllib.parse.quote(text)
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        css = response.read().decode("utf-8")
    match = re.search(r"src: url\((https://[^)]+)\)", css)
    if not match:
        raise RuntimeError("No font URL found in Google Fonts response")
    with urllib.request.urlopen(match.group(1), timeout=30) as response:
        data = response.read()
    if not data.startswith(b"wOF2"):
        raise RuntimeError("Expected WOFF2 payload")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.write(data)
    license_url = "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserifsc/OFL.txt"
    with urllib.request.urlopen(license_url, timeout=30) as response:
        license_text = response.read()
    with open(LICENSE_OUT, "wb") as fh:
        fh.write(license_text)
    print(f"glyphs={len(chars)} woff2_bytes={len(data)} out={OUT}")


if __name__ == "__main__":
    main()
