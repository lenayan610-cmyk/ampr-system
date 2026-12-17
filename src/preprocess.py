import cv2


def crop_and_enhance_plate(image, bbox=None):
    """
    Crops the detected plate (or uses the full image if no box was found),
    enhances contrast, and returns a clean image for OCR.
    """
    if bbox is not None:
        x, y, w, h = bbox
        pad_x = int(w * 0.05)
        pad_y = int(h * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)
        plate_crop = image[y1:y2, x1:x2]
    else:
        plate_crop = image

    # Resize up slightly so small characters are easier for OCR to read
    plate_resized = cv2.resize(plate_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate_resized, cv2.COLOR_BGR2GRAY)

    # CLAHE improves contrast under uneven lighting or glare
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Light denoising while keeping character edges crisp
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    return denoised
