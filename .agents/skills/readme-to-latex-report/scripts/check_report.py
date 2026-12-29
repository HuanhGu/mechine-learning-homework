#!/usr/bin/env python3
"""Validate a LaTeX report: image paths, placeholders, and optional compiled PDF."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex", help="path to report.tex")
    parser.add_argument("pdf", nargs="?", help="path to compiled PDF (optional)")
    args = parser.parse_args()

    tex_path = Path(args.tex).resolve()
    if not tex_path.exists():
        print(f"ERROR: TeX file not found: {tex_path}")
        return 1
    text = tex_path.read_text(encoding="utf-8")

    errors = 0
    missing = []
    for match in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        image = match.group(1).strip()
        image_path = Path(image)
        if not image_path.is_absolute():
            image_path = tex_path.parent / image_path
        if not image_path.exists():
            missing.append(image)
    if missing:
        errors += len(missing)
        print("Missing images:")
        for item in missing:
            print(f"  - {item}")
    else:
        print("Images: all referenced files exist")

    placeholders = []
    for token in ("RESULTS_PLACEHOLDER", "FINAL_PLACEHOLDER", "CONCLUSIONS_PLACEHOLDER", "ONLINE_TIME", "TODO"):
        if token in text:
            placeholders.append(token)
    if placeholders:
        errors += len(placeholders)
        print("Unresolved placeholders in TeX:", ", ".join(placeholders))
    else:
        print("TeX placeholders: none")

    # Check preferred layout settings.
    if r"\pagestyle{plain}" not in text:
        print("WARN: \\pagestyle{plain} not found (page header/footer may not match request)")
    if "section/format" in text and "raggedright" in text:
        print("Layout: section left alignment setting present")
    else:
        print("WARN: section left-alignment setting not found")

    if args.pdf:
        pdf_path = Path(args.pdf).resolve()
        if not pdf_path.exists():
            print(f"ERROR: PDF not found: {pdf_path}")
            return 1
        print(f"PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")
        try:
            import pymupdf

            doc = pymupdf.open(str(pdf_path))
            print(f"PDF pages: {doc.page_count}")
            full_text = "\n".join(page.get_text() for page in doc)
            for bad in ("??", "PLACEHOLDER", "ONLINE_TIME"):
                if bad in full_text:
                    errors += 1
                    print(f"ERROR: found unresolved text in PDF: {bad}")
            doc.close()
        except ImportError:
            print("WARN: pymupdf not installed; skipped PDF text/page check")
        except Exception as exc:  # pragma: no cover - defensive CLI tool
            errors += 1
            print(f"ERROR: failed to read PDF: {exc}")

    print("OK" if errors == 0 else f"FAILED with {errors} error(s)")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
