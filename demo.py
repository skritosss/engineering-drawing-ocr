"""Run the public preprocessing pipeline on a synthetic technical drawing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.preprocessing_reference import preprocess_for_ocr


def synthetic_drawing() -> Image.Image:
    page = Image.new("RGB", (1000, 600), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=22)
    draw.rectangle((25, 25, 975, 575), outline="black", width=2)
    draw.rectangle((180, 130, 660, 360), outline="black", width=3)
    draw.ellipse((350, 170, 490, 310), outline="black", width=3)
    draw.line((180, 400, 660, 400), fill="black", width=2)
    for x in (180, 660):
        draw.line((x, 375, x, 420), fill="black", width=2)
    draw.text((380, 420), "480 mm", font=font, fill="black")
    draw.line((25, 490, 975, 490), fill="black", width=2)
    draw.text((45, 510), "SYNTHETIC DEMO | PART A-001 | SCALE 1:5", font=font, fill="black")
    draw.text((45, 545), "No customer drawing or trained recognizer included", font=font, fill="black")
    return page


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    source = synthetic_drawing()
    result = preprocess_for_ocr(source)
    source.save(output / "synthetic-drawing.png")
    result.processed.save(output / "preprocessed.png")
    preview = Image.new("RGB", (2000, 600), "white")
    preview.paste(source, (0, 0))
    preview.paste(result.processed.convert("RGB"), (1000, 0))
    preview.save(output / "comparison.png")
    report = {
        "input": "synthetic-drawing.png",
        "output": "preprocessed.png",
        "size": list(result.processed.size),
        "mode": result.processed.mode,
        "deskew_angle": result.deskew_angle,
        "lines_detected": result.lines_detected,
        "mean_intensity": result.mean_intensity,
        "recognition_performed": False,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    print(json.dumps(run(parser.parse_args().output), indent=2))
