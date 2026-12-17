# Automated Number Plate Recognition (ANPR) System

## Objective
Build a system that detects vehicle number plates from traffic images, enhances and segments the plate region, and applies Optical Character Recognition (OCR) to extract the registration number for toll and parking automation.

## Dataset
This project supports freely available datasets such as:
- Indian Vehicle Number Plate Dataset (Kaggle)
- OpenALPR Dataset
- CCPD (Chinese City Parking Dataset)

Note: Large dataset folders are not uploaded to this repository. Download the dataset separately and place test images inside `samples/`.

## Project Structure
- `src/detect.py` — Locates the number plate region in an input image.
- `src/preprocess.py` — Crops, converts to grayscale, and enhances contrast for clearer text.
- `src/ocr.py` — Reads characters from the processed plate image using OCR.
- `src/main.py` — Runs the full pipeline on a sample image and prints the detected number.
- `samples/` — Sample vehicle images for testing.

## Setup & How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
