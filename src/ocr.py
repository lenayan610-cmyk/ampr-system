import re
import easyocr


class PlateOCRReader:
    def __init__(self, languages=None):
        if languages is None:
            languages = ["en"]
        self.reader = easyocr.Reader(languages, gpu=False)

    def extract_plate_text(self, processed_plate):
        """
        Runs OCR on the preprocessed plate image and cleans up unwanted symbols.
        """
        results = self.reader.readtext(processed_plate)
        raw_parts = [text for (_, text, confidence) in results if confidence >= 0.25]
        combined = " ".join(raw_parts).upper()

        # Keep only letters, numbers, and spaces
        cleaned = re.sub(r"[^A-Z0-9\s]", "", combined)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
