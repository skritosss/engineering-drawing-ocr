# Architecture Notes

The private project explored OCR support for engineering drawings where text is often small, compressed, rotated, noisy, or placed inside title-block tables.

## High-Level Pipeline

```text
PDF / image page
  -> render / normalize page
  -> preprocess for OCR
  -> detect candidate regions
  -> OCR engine or custom recognizer
  -> postprocess recognized text
  -> store / review extracted fields
```

## Main Components

| Component | Responsibility |
| --- | --- |
| Page preprocessing | Normalize contrast, reduce noise, sharpen text, deskew page fragments |
| Region handling | Focus OCR on meaningful drawing areas instead of the full sheet |
| OCR backend | Switch between an external OCR engine and a custom recognizer branch |
| Custom recognizer | CRNN + CTC model for cropped technical text lines |
| Evaluation | Compare outputs on manually checked crops and track character-level errors |

## Design Notes

- Drawings are visually dense, so full-page OCR can produce a lot of noise.
- Preprocessing matters because thin strokes, scan artifacts, and table lines often degrade recognition.
- A custom recognizer is useful when general OCR is weak on narrow technical lettering.
- The practical path is iterative: synthetic data first, then manually verified real crops, then mixed training.
