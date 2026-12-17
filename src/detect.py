import cv2


def detect_plate_region(image):
    """
    Finds candidate rectangular regions that could be a number plate.
    Uses simple contour filtering so it runs cleanly even without heavy model weights.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blurred, 30, 200)

    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    img_height, img_width = gray.shape

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0:
            continue

        aspect_ratio = w / float(h)
        area = w * h
        min_area = (img_width * img_height) * 0.005

        # Number plates are typically wider than tall and moderately sized
        if 2.0 <= aspect_ratio <= 6.5 and area >= min_area:
            return (x, y, w, h)

    return None
