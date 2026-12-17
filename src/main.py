import os
import cv2
from detect import detect_plate_region
from preprocess import crop_and_enhance_plate
from ocr import PlateOCRReader


def run_anpr(image_path):
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        print("Add a sample car image to the 'samples' folder or update image_path in src/main.py.")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    bbox = detect_plate_region(image)
    processed_plate = crop_and_enhance_plate(image, bbox)

    ocr_reader = PlateOCRReader(languages=["en"])
    plate_number = ocr_reader.extract_plate_text(processed_plate)

    print("Detected Bounding Box (x, y, w, h):", bbox)
    print("Extracted Registration Number:", plate_number if plate_number else "No clear text detected")

    # Save processed plate preview so you can inspect it
    os.makedirs("outputs", exist_ok=True)
    output_path = os.path.join("outputs", "processed_plate.png")
    cv2.imwrite(output_path, processed_plate)
    print("Saved enhanced plate image to:", output_path)


if __name__ == "__main__":
    sample_image = os.path.join("samples", "car1.jpg")
    run_anpr(sample_image)
