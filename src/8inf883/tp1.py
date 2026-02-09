# ------------------------------------------------------------------
# Vision Artificielle et Traitement des images - Travaux Pratique 1
# - Prof : Julien Maitre, Ph.D.
# - Etudiant : E. Jonathan E. MANYOL
# - Code Permanent: EBOE11120000
# ------------------------------------------------------------------

## Objectif:

# Dans ce travail pratique, l'objectif est de résoudre un problème concret en s'aidant de l'ensemble des outils 
# d'analyse et traitement d'image qui ont été abordés des chapitres 1 à 6: 
# - Les bases des images
# - Les formes simples
# - Les histogrammes et quelque algorithmes utiles
# - Les operations arithmétiques, transformations 
# - Les filtres d'images
# - Le seuillage, les operations morphologique et les contours


# I. Implementation

## Packages Import 
import os
import cv2
import numpy as np


### 1.1. Help functions for evidence creation & checking
def to_bgr(img):
    """Ensure image is 3-channel BGR for stacking."""
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def draw_info_panel(mask, lines, width=None):
    """
    Put text on top of a mask (converted to BGR).
    """
    panel = to_bgr(mask.copy())
    if width is not None:
        panel = cv2.resize(panel, (width, int(panel.shape[0] * width / panel.shape[1])))

    y = 28
    for line in lines:
        # outline
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
    return panel

def make_debug_strip(panels, target_h=260):
    """
     - panels: list of (title, image_bgr)
     - returns a single horizontal inline image
    """
    resized = []
    for title, img in panels:
        if img is None:
            continue
        img = to_bgr(img)

        # resize to same height
        h, w = img.shape[:2]
        scale = target_h / float(h)
        img_r = cv2.resize(img, (int(w * scale), target_h), interpolation=cv2.INTER_NEAREST)

        # add title bar
        # --- Title styling --- 
        TITLE_FONT = 2
        TITLE_THICKNESS = 3
        PAD_X = 12
        PAD_Y = 12

        # --- compute text size ---
        (text_w, text_h), baseline = cv2.getTextSize( title, cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT, TITLE_THICKNESS)

        # --- title bar height ---
        TITLE_BAR_H = text_h + baseline + 2 * PAD_Y
        bar = np.zeros((TITLE_BAR_H, img_r.shape[1], 3), dtype=np.uint8)

        # --- compute centered position ---
        x = (bar.shape[1] - text_w) // 2
        y = (bar.shape[0] + text_h) // 2

        cv2.putText(bar, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, TITLE_FONT, (255, 255, 255), TITLE_THICKNESS, cv2.LINE_AA)


        resized.append(np.vstack([bar, img_r]))

    if not resized:
        return None
    return np.hstack(resized)


# -----------------------------
# Parameters 
# -----------------------------
GAUSSIAN_KERNEL = (5, 5) # Can be changed 
MIN_CONTOUR_AREA = 90000 # 90000  # 500 etc.
MASK_AREA = 'center' #'center'  #or 'bottom'
FLOOR_RATIO = 1 #0.85  # bottom 60% of the image
MODE = "hsv" # or gray

# -----------------------------
# Preprocessing function
# -----------------------------
def preprocess_image(img, mode=MODE):
    """
    Convert to grayscale or HSV (V channel), normalize illumination, and smooth.
    
    mode:
        - "gray": grayscale
        - "hsv": HSV value channel
    """
    if mode == "hsv":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        intensity = hsv[:, :, 2]  # V channel
    else:
        intensity = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Contrast normalization (robust to lighting changes)
    clahe = cv2.createCLAHE(clipLimit=40.0, tileGridSize=(8, 8))
    intensity_eq = clahe.apply(intensity)

    # Noise reduction
    blurred = cv2.GaussianBlur(intensity_eq, GAUSSIAN_KERNEL, 0)

    return blurred

# -----------------------------
# Floor mask creation
# -----------------------------
def create_floor_mask(shape, ratio=FLOOR_RATIO):
    """
    Create a binary mask corresponding to the bottom part of the image.
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    start_y = int(h * (1 - ratio))
    mask[start_y:, :] = 255
    return mask

def create_center_mask(shape, height_ratio=FLOOR_RATIO, width_ratio=FLOOR_RATIO):
    """
    Create a binary mask focusing on the central rectangular region.

    Parameters:
    - shape: (height, width) of the image
    - height_ratio: fraction of height to keep (0–1)
    - width_ratio: fraction of width to keep (0–1)
    """

    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # Size of the central rectangle
    rect_h = int(h * height_ratio)
    rect_w = int(w * width_ratio)

    # Center coordinates
    center_y = h // 2
    center_x = w // 2

    # Rectangle boundaries
    y1 = center_y - rect_h // 2
    y2 = center_y + rect_h // 2

    x1 = center_x - rect_w // 2
    x2 = center_x + rect_w // 2

    # Fill central region
    mask[y1:y2, x1:x2] = 255

    return mask


# -----------------------------
# Main processing function
# -----------------------------

def process_room(room_path, output_path, debug=True, debug_output_path=None, floor_mask_area=MASK_AREA):
    """
    Detect changes in a room by comparing each image to a reference image and highlight detected objects using bounding boxes.

    The function applies a common image processing pipeline to all images of a given room, saves the final detection results, and optionally generates
    debug visualizations showing intermediate processing steps.

    Parameters
    ----------
    room_path : str
        Path to the directory containing the images of a room.
    output_path: str
        Directory where the output images are saved
    debug : bool, optional
        Enable generation of debug visualization images.
    debug_output_path : str or None, optional
        Directory where debug images are saved.
    floor_mask_area : str – 'center' or 'bottom'
        Define the ROI
    """


    print(f"\nProcessing room: {os.path.basename(room_path)}")

    ref_path = os.path.join(room_path, "Reference.JPG")
    ref_img = cv2.imread(ref_path)

    if ref_img is None:
        print("Reference image not found!")
        return

    # Use the global MODE consistently
    ref_proc = preprocess_image(ref_img, mode=MODE)
    h, w = ref_proc.shape

    # ROI mask (you are currently using center mask)
    if floor_mask_area == 'bottom':
        floor_mask = create_floor_mask((h, w), ratio=FLOOR_RATIO)
    else: floor_mask = create_center_mask((h, w))  

    for filename in os.listdir(room_path):
        if filename.startswith("IMG") and filename.endswith(".JPG"):
            img_path = os.path.join(room_path, filename)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (w, h))
            img_proc = preprocess_image(img, mode=MODE)

            # Absolute difference
            diff = cv2.absdiff(img_proc, ref_proc)

            # Threshold (Otsu)
            _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Morphological cleaning
            kernel = np.ones((5, 5), np.uint8)
            mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

            # Keep only ROI changes 
            mask_floor = cv2.bitwise_and(mask_clean, floor_mask)

            # Find contours
            contours, _ = cv2.findContours(mask_floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Draw detections
            output_img = img.copy()
            kept = 0

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > MIN_CONTOUR_AREA:
                    x, y, w_box, h_box = cv2.boundingRect(cnt)
                    cv2.rectangle(
                        output_img,
                        (x, y),
                        (x + w_box, y + h_box),
                        (0, 0, 255),
                        2)
                    kept += 1

            # -----------------------------
            # Save final output FIRST
            # -----------------------------
            os.makedirs(output_path, exist_ok=True)
            out_name = filename.replace(".JPG", "_out.JPG")
            out_path = os.path.join(output_path, out_name)
            cv2.imwrite(out_path, output_img)

            # -----------------------------
            # DEBUG STRIP (reuse existing images — no recompute)
            # -----------------------------
            if debug:
                # Normalize diff for visualization
                diff_vis = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

                # Reload saved output to guarantee panel == saved file
                output_saved = cv2.imread(out_path)

                # Build info overlay (match actual setup!)
                info_lines = [
                    f"mode={MODE}",
                    f"ROI={MASK_AREA} mask",
                    "CLAHE clipLimit=40.0",
                    f"MIN_CONTOUR_AREA={MIN_CONTOUR_AREA}",
                    f"contours={len(contours)}",
                    f"kept_boxes={kept}",
                ]
                mask_info = draw_info_panel(mask_floor, info_lines)

                strip = make_debug_strip(
                    [
                        ("Reference", ref_img),
                        ("Current + Boxes", output_saved),
                        ("AbsDiff", diff_vis),
                        ("Mask (Otsu)", mask),
                        ("Mask ROI + info", mask_info),
                    ],
                    target_h=1000, #640,
                )

                if strip is not None:
                    SCALE = 5  # 1.5, 2.0, 2.5 
                    strip_big = cv2.resize(strip, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
                    if debug_output_path is None:
                        debug_output_path = os.path.join(output_path, "_debug")
                    os.makedirs(debug_output_path, exist_ok=True)
                    debug_name = filename.replace(".JPG", "_debug_strip.jpg")
                    cv2.imwrite(os.path.join(debug_output_path, debug_name), strip_big)

            print(f"  -> {filename} processed")



# -----------------------------
# Main function
# -----------------------------


def main(data_root, debug=True):

    # Directory where the output images are saved
    output_root = f'../../data/outputs_tp1_k{GAUSSIAN_KERNEL[0]}_MinCtr{MIN_CONTOUR_AREA}_Mask-{MASK_AREA}_Mode-{MODE}_FloorRatio-{100*FLOOR_RATIO}'
    for room_name in ["Chambre", "Cuisine", "Salon"]:
        room_path = os.path.join(data_root, room_name)
        out_path = os.path.join(output_root, room_name)

        if os.path.isdir(room_path):
            process_room(
                room_path,
                out_path,
                debug=debug,
                debug_output_path=os.path.join(out_path, "_debug"))



if __name__ == "__main__":
    # Example usage:
    # python tp1.py path/to/Images-tp1
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tp1.py <Images-tp1 path>")
    else:
        main(sys.argv[1])
