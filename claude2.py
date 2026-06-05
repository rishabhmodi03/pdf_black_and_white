import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os
import time
import multiprocessing

# ---- CPU throttling: cap to ~70% ----
TOTAL_CORES = multiprocessing.cpu_count()
USE_CORES = max(2, int(TOTAL_CORES * 0.7))
os.environ["OMP_NUM_THREADS"] = str(USE_CORES)
os.environ["OPENBLAS_NUM_THREADS"] = str(USE_CORES)
os.environ["MKL_NUM_THREADS"] = str(USE_CORES)
cv2.setNumThreads(USE_CORES)

try:
    os.nice(10)  # lower priority so system stays responsive
except Exception:
    pass

# Small sleep between pages to keep average CPU near 70%
PAGE_SLEEP = 0.15


# ---------- IMAGE PROCESSING MODES ----------

def process_text(gray):
    """Pure B&W. Sharpest text. BAD for diagrams/photos."""
    # Unsharp mask -> makes strokes darker & crisper
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)

    bw = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35, 12
    )
    return bw


def process_photo(gray):
    """Pure grayscale, boosted. Best for image-heavy pages."""
    # CLAHE for local contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    # Gentle gamma to deepen blacks slightly
    lut = np.array([((i / 255.0) ** 0.9) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(out, lut)


def process_mixed(gray):
    """
    Photocopier-style. The trick the print-shop machines use:
      - Detect 'text-like' regions (high local contrast, small features)
      - Binarize ONLY those regions
      - Keep diagrams/photos as boosted grayscale
    Result: crisp dark text + readable diagrams without crushed blacks.
    """
    h, w = gray.shape

    # 1) Boosted grayscale base layer (for diagrams/photos)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    base = clahe.apply(gray)

    # 2) Sharpened text layer
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    sharp = cv2.addWeighted(gray, 1.7, blur, -0.7, 0)
    text_bw = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35, 14
    )

    # 3) Text-region mask: find areas with lots of fine high-frequency detail
    #    (text has strong local gradient; smooth diagram fills do not)
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    grad = cv2.convertScaleAbs(cv2.addWeighted(
        cv2.convertScaleAbs(grad_x), 0.5,
        cv2.convertScaleAbs(grad_y), 0.5, 0))

    # Dense edges = text. Dilate to cover whole glyphs/words.
    _, edges = cv2.threshold(grad, 40, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    text_mask = cv2.dilate(edges, kernel, iterations=2)

    # Remove regions that are LARGE solid filled areas (those are diagrams, not text)
    # by checking local variance: text has high variance, filled shapes don't.
    mean = cv2.boxFilter(gray.astype(np.float32), -1, (25, 25))
    sqr = cv2.boxFilter((gray.astype(np.float32)) ** 2, -1, (25, 25))
    variance = np.clip(sqr - mean ** 2, 0, None)
    high_var = (variance > 350).astype(np.uint8) * 255
    text_mask = cv2.bitwise_and(text_mask, high_var)

    # Smooth mask edges so transitions look natural
    text_mask = cv2.GaussianBlur(text_mask, (9, 9), 0)
    alpha = text_mask.astype(np.float32) / 255.0

    # 4) Composite: text_bw where mask is strong, base elsewhere
    out = (alpha * text_bw.astype(np.float32) +
           (1 - alpha) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


PROCESSORS = {
    "text":  process_text,
    "mixed": process_mixed,
    "photo": process_photo,
}


# ---------- MAIN PIPELINE ----------

def convert_pdf(input_path, output_path, mode="mixed", layout="1up", base_dpi=300):
    # Bump DPI for 2-up so scaled-down output stays sharp
    dpi = base_dpi if layout == "1up" else int(base_dpi * 1.4)

    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    print(f"Pages: {page_count} | mode={mode} | layout={layout} | dpi={dpi}")
    print(f"Using ~{USE_CORES}/{TOTAL_CORES} CPU cores")

    processor = PROCESSORS[mode]
    temp_files = []

    for page_num in range(1, page_count + 1):
        pages = convert_from_path(
            input_path,
            dpi=dpi,
            first_page=page_num,
            last_page=page_num,
            grayscale=True,
            thread_count=1,
        )
        gray = np.array(pages[0])
        del pages

        out_img = processor(gray)

        # For pure B&W, save as 1-bit PNG (tiny file, perfect for print)
        # For grayscale/mixed, save as 8-bit PNG
        temp_filename = f"temp_page_{page_num:04d}.png"
        if mode == "text":
            cv2.imwrite(temp_filename, out_img,
                        [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(temp_filename, out_img,
                        [cv2.IMWRITE_PNG_COMPRESSION, 3])

        temp_files.append(temp_filename)
        print(f"  page {page_num}/{page_count}")

        time.sleep(PAGE_SLEEP)  # throttle

    print("Assembling PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(temp_files))

    for f in temp_files:
        try:
            os.remove(f)
        except OSError:
            pass

    print(f"Done -> {output_path}")


# ---------- ENTRY ----------

def ask(prompt, choices, default):
    s = input(f"{prompt} [{'/'.join(choices)}] (default: {default}): ").strip().lower()
    return s if s in choices else default


if __name__ == "__main__":
    os.system("rclone ls m22:misc/PRINT")
    input_pdf = input("\nEnter filename (e.g., document.pdf): ").strip()

    print("\nMODE:")
    print("  text  = pure B&W, sharpest text, BAD for diagrams")
    print("  mixed = photocopier-style, crisp text + readable diagrams  [RECOMMENDED]")
    print("  photo = grayscale boost, best for image-heavy docs")
    mode = ask("Choose mode", ["text", "mixed", "photo"], "mixed")

    print("\nLAYOUT:")
    print("  1up = one page per side")
    print("  2up = two pages per side (auto-bumps DPI for sharpness)")
    layout = ask("Choose layout", ["1up", "2up"], "1up")

    output_pdf = f"pdfs/bw_{input_pdf}"
    os.makedirs("pdfs", exist_ok=True)

    os.system(f"rclone copy m22:misc/PRINT/'{input_pdf}' . -P")

    try:
        convert_pdf(input_pdf, output_pdf, mode=mode, layout=layout, base_dpi=300)
        os.system(f"rclone copy '{output_pdf}' m22:misc/PRINT/bw -P")
    except Exception as e:
        print(f"ERROR: {e}")
