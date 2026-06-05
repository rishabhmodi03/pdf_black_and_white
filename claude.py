import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

TEMP_DIR = "temp_pages"


def enhance_page(gray_image, mode="text", bold=False):
    """
    Process a grayscale page for optimal print quality.

    mode: "text"  -> clean binary (best for pure text, sharp edges)
          "mixed" -> grayscale with contrast boost (best for text + images)
    bold: slightly thicken strokes without destroying quality
    """
    # 1. Denoise lightly (preserves edges, removes scanner speckle)
    gray_image = cv2.fastNlMeansDenoising(gray_image, None, h=7,
                                          templateWindowSize=7,
                                          searchWindowSize=21)

    # 2. Unsharp mask — sharpens text edges BEFORE thresholding
    blurred = cv2.GaussianBlur(gray_image, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(gray_image, 1.6, blurred, -0.6, 0)

    if mode == "text":
        # Otsu gives globally optimal threshold for bimodal (text) pages
        _, bw = cv2.threshold(sharpened, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if bold:
            # Mild bolding: 2x2 kernel, single iteration — keeps quality high
            kernel = np.ones((2, 2), np.uint8)
            bw = cv2.erode(bw, kernel, iterations=1)
        return bw

    else:  # "mixed" — keep grayscale, just boost contrast
        # CLAHE: local contrast enhancement, great for scans with shadows
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(sharpened)
        # Stretch black point so text prints solid
        enhanced = np.clip((enhanced.astype(np.int16) - 30) * 1.2,
                           0, 255).astype(np.uint8)
        return enhanced


def process_page(args):
    input_path, page_num, dpi, mode, bold = args
    pages = convert_from_path(input_path, dpi=dpi,
                              first_page=page_num, last_page=page_num,
                              grayscale=True, thread_count=1)
    gray = np.array(pages[0])
    processed = enhance_page(gray, mode=mode, bold=bold)

    temp_filename = os.path.join(TEMP_DIR, f"page_{page_num:05d}.png")
    cv2.imwrite(temp_filename, processed,
                [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return page_num, temp_filename


def convert_pdf(input_path, output_path, dpi=300, mode="text",
                bold=False, workers=4):
    os.makedirs(TEMP_DIR, exist_ok=True)

    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    print(f"Pages: {page_count} | DPI: {dpi} | Mode: {mode} | Bold: {bold}")

    tasks = [(input_path, p, dpi, mode, bold)
             for p in range(1, page_count + 1)]
    results = {}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_page, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            page_num, fname = fut.result()
            results[page_num] = fname
            print(f"  [{i}/{page_count}] page {page_num} done")

    ordered_files = [results[p] for p in sorted(results)]

    print("Assembling PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(ordered_files))

    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(f"✓ Saved: {output_path}")


if __name__ == "__main__":
    os.makedirs("pdfs", exist_ok=True)
    os.system("rclone ls m22:misc/PRINT")

    input_pdf = input("\nEnter filename (e.g., document.pdf): ").strip()

    print("\n--- Print Layout ---")
    print("  1) One page per side  (single-up)")
    print("  2) Two pages per side (2-up)")
    layout = input("Choice [1/2]: ").strip() or "1"

    print("\n--- Content Type ---")
    print("  1) Pure text / scanned book (sharp B&W)")
    print("  2) Text + images / diagrams (grayscale)")
    content = input("Choice [1/2]: ").strip() or "1"

    bold_in = input("\nBolden text slightly? [y/N]: ").strip().lower()
    bold = bold_in == "y"

    # 2-up needs higher DPI since pages get scaled to ~50% size
    dpi = 400 if layout == "2" else 300
    mode = "text" if content == "1" else "mixed"

    output_pdf = f"pdfs/bw_{input_pdf}"

    os.system(f"rclone copy m22:misc/PRINT/'{input_pdf}' . -P")

    try:
        convert_pdf(input_pdf, output_pdf, dpi=dpi,
                    mode=mode, bold=bold, workers=4)
        os.system(f"rclone copy '{output_pdf}' m22:misc/PRINT/bw -P")
    except Exception as e:
        print(f"Error: {e}")
        shutil.rmtree(TEMP_DIR, ignore_errors=True)
