import cv2
import numpy as np
import img2pdf
import os
import subprocess
import re
import shutil

TEMP_DIR = "temp_pages"

def get_pdf_page_count(input_path):
    """Gets total page count using a lightweight pdfinfo system call."""
    try:
        result = subprocess.run(["pdfinfo", input_path], capture_output=True, text=True, check=True)
        for line in result.stdout.splitlines():
            if line.startswith("Pages:"):
                return int(line.split(":")[1].strip())
    except Exception as e:
        print(f"Error reading PDF info: {e}")
    return 0


def process_page(gray, mode="bold"):
    """Optimized low-RAM image processing."""
    bg = cv2.medianBlur(gray, 21)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=15)
    norm = cv2.divide(gray, bg, scale=255)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    if mode == "darker":
        gamma = 0.55
    elif mode == "crisp":
        gamma = 0.85
    else:  # bold
        gamma = 0.65
    
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    norm = cv2.LUT(norm, lut)

    blur = cv2.GaussianBlur(norm, (0, 0), sigmaX=1.2)
    norm = cv2.addWeighted(norm, 1.6, blur, -0.6, 0)

    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if mode == "bold":
        kernel = np.ones((2, 2), np.uint8)
        bw = cv2.erode(bw, kernel, iterations=1)
    elif mode == "darker":
        kernel = np.ones((2, 3), np.uint8)
        bw = cv2.erode(bw, kernel, iterations=1)

    return bw


def convert_pdf(input_path, output_path, dpi=250, mode="bold"):
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR, exist_ok=True)

    page_count = get_pdf_page_count(input_path)
    if page_count == 0:
        print("Could not determine page count. Exiting.")
        return

    print(f"\nTotal pages to process: {page_count} | mode={mode} | dpi={dpi}")
    print("Starting real-time streaming pipeline...\n")

    final_page_files = []

    # Loop through pages one by one
    for page_num in range(1, page_count + 1):
        # 1) Extract exactly ONE page from the PDF directly to disk
        prefix = os.path.join(TEMP_DIR, f"raw_{page_num}")
        subprocess.run([
            "pdftoppm", "-png", "-gray", 
            "-f", str(page_num), "-l", str(page_num), 
            "-r", str(dpi), input_path, prefix
        ], check=True)

        # pdftoppm appends suffixes like "-1.png", find the actual file generated
        raw_file = os.path.join(TEMP_DIR, f"raw_{page_num}-{page_num:03d}.png")
        if not os.path.exists(raw_file):
            # Fallback check if it padded with zeros depending on pdftoppm version
            raw_file = os.path.join(TEMP_DIR, f"raw_{page_num}-{page_num}.png")

        # 2) Read and Process immediately
        gray = cv2.imread(raw_file, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  [!] Failed to read page {page_num}")
            continue

        bw = process_page(gray, mode=mode)

        # 3) Save processed image as the final version
        processed_file = os.path.join(TEMP_DIR, f"processed_{page_num:05d}.png")
        cv2.imwrite(processed_file, bw, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        final_page_files.append(processed_file)

        # 4) Instant Feedback & Memory Cleanup
        print(f"  [->] Finished page {page_num}/{page_count} successfully.")
        
        # Delete the raw source image immediately to keep disk usage near zero
        try: os.remove(raw_file)
        except: pass
        del gray, bw

    print("\nAll pages processed! Assembling final PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(final_page_files))

    # Cleanup processed temp files
    shutil.rmtree(TEMP_DIR)
    print(f"Done -> {output_path}")


def ask_choice(prompt, options, default):
    print(prompt)
    for k, v in options.items():
        mark = " (default)" if k == default else ""
        print(f"  {k}) {v}{mark}")
    c = input("Choice: ").strip().lower()
    return c if c in options else default


if __name__ == "__main__":
    os.system("rclone ls m22:misc/PRINT")
    input_pdf = input("\nEnter filename (e.g., document.pdf): ").strip()

    layout = ask_choice(
        "\nPrint layout?",
        {"1": "One page per side (normal)", "2": "Two pages per side (2-up)"},
        "1"
    )
    dpi = 250 if layout == "1" else 350

    mode = ask_choice(
        "\nQuality mode?",
        {
            "bold":   "Bold dark text + clean diagrams [RECOMMENDED]",
            "darker": "Extra thick & dark (if printer prints light)",
            "crisp":  "Sharp thin text (if source already has thick text)",
        },
        "bold"
    )

    output_pdf = f"pdfs/bw_{input_pdf}"
    os.makedirs("pdfs", exist_ok=True)
    os.system(f"rclone copy m22:misc/PRINT/'{input_pdf}' . -P")

    try:
        convert_pdf(input_pdf, output_pdf, dpi=dpi, mode=mode)
        os.system(f"rclone copy '{output_pdf}' m22:misc/PRINT/bw -P")
    except Exception as e:
        print(f"Error: {e}")
