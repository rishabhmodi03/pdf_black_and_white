import cv2
import numpy as np
import img2pdf
import os
import subprocess
import shutil

# --- Throttling completely removed for max speed ---
TEMP_DIR = "temp_pages"


def get_pdf_page_count(input_path):
    """Instantly gets total page count using a lightweight pdfinfo system call."""
    try:
        result = subprocess.run(["pdfinfo", input_path], capture_output=True, text=True, check=True)
        for line in result.stdout.splitlines():
            if line.startswith("Pages:"):
                return int(line.split(":")[1].strip())
    except Exception as e:
        print(f"Error reading PDF info: {e}")
    return 0


# ---------- UNTOUCHED IMAGE PROCESSING MODES (OPTIMIZED FOR RAM) ----------

def process_text(gray):
    """Pure B&W. Sharpest text."""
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
    """Pure grayscale, boosted."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    
    lut = np.array([((i / 255.0) ** 0.9) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(out, lut)


def process_mixed(gray):
    """
    Photocopier-style: Crisp text-regions blended with boosted diagram regions.
    Optimized to reduce intermediate float32 memory allocations.
    """
    # 1) Boosted grayscale base layer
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

    # 3) Text-region mask (Sobel gradients)
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    grad = cv2.convertScaleAbs(cv2.addWeighted(
        cv2.convertScaleAbs(grad_x), 0.5,
        cv2.convertScaleAbs(grad_y), 0.5, 0))

    _, edges = cv2.threshold(grad, 40, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    text_mask = cv2.dilate(edges, kernel, iterations=2)

    # Local variance check to omit large solid filled blocks
    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, -1, (25, 25))
    sqr = cv2.boxFilter(gray_f ** 2, -1, (25, 25))
    variance = np.clip(sqr - mean ** 2, 0, None)
    high_var = (variance > 350).astype(np.uint8) * 255
    text_mask = cv2.bitwise_and(text_mask, high_var)

    # Smooth mask edges
    text_mask = cv2.GaussianBlur(text_mask, (9, 9), 0)
    alpha = text_mask.astype(np.float32) / 255.0

    # 4) Final Composition
    out = (alpha * text_bw.astype(np.float32) + (1 - alpha) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


PROCESSORS = {
    "text":  process_text,
    "mixed": process_mixed,
    "photo": process_photo,
}


# ---------- STREAMING REAL-TIME PIPELINE ----------

def convert_pdf(input_path, output_path, mode="mixed", layout="1up", base_dpi=300):
    dpi = base_dpi if layout == "1up" else int(base_dpi * 1.4)

    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR, exist_ok=True)

    page_count = get_pdf_page_count(input_path)
    if page_count == 0:
        print("Could not determine page count. Exiting.")
        return

    print(f"\nTotal pages: {page_count} | mode={mode} | layout={layout} | dpi={dpi}")
    print("Processing real-time streaming pipeline...\n")

    processor = PROCESSORS[mode]
    final_page_files = []

    for page_num in range(1, page_count + 1):
        # 1) Extract exactly ONE page to disk using pdftoppm
        prefix = os.path.join(TEMP_DIR, f"raw_{page_num}")
        subprocess.run([
            "pdftoppm", "-png", "-gray", 
            "-f", str(page_num), "-l", str(page_num), 
            "-r", str(dpi), input_path, prefix
        ], check=True)

        # Target the exact padded string syntax outputted by pdftoppm (-001.png, -002.png)
        raw_file = os.path.join(TEMP_DIR, f"raw_{page_num}-{page_num:03d}.png")

        # 2) Read instantly as Grayscale NumPy array
        gray = cv2.imread(raw_file, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  [!] Failed to read page {page_num}")
            continue

        # 3) Process image using selected mode
        out_img = processor(gray)

        # 4) Overwrite the processed image straight to disk
        # Compression level 1 is used here for maximum I/O saving speeds
        processed_file = os.path.join(TEMP_DIR, f"processed_{page_num:05d}.png")
        cv2.imwrite(processed_file, out_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        final_page_files.append(processed_file)

        # 5) Print live visual feedback & dump memory variables
        print(f"  [->] Finished page {page_num}/{page_count} successfully.")
        
        try: os.remove(raw_file)
        except: pass
        del gray, out_img

    print("\nAll pages processed! Assembling final PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(final_page_files))

    # Cleanup processed files
    shutil.rmtree(TEMP_DIR)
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
