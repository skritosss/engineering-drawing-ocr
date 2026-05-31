# Training Loop Notes

The private prototype used an experimental training loop for a custom OCR recognizer.

## Dataset Strategy

1. Generate synthetic text-line crops with technical-style fonts.
2. Add scan-like noise, blur, skew, and table-line artifacts.
3. Extract candidate text-line crops from real drawings.
4. Manually verify or correct selected real labels.
5. Mix synthetic and real samples into a training corpus.

## Model Strategy

The reference recognizer follows a common CRNN + CTC approach:

- convolutional layers extract visual features;
- recurrent layers model the line as a sequence;
- CTC loss allows training without character-level alignment.

## Evaluation Strategy

The useful metrics were:

- validation loss during training;
- character error rate on validation samples;
- manual comparison of recognized text on real cropped lines;
- separate checks for title-block regions.

## Public Limitation

This repository does not publish model weights, real labels, private drawings, or exact production evaluation artifacts. The goal is to demonstrate the engineering approach without exposing the original working dataset or client/project context.
