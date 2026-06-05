import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os
import time

# Limit CPU usage to ~70%
os.environ["OMP_NUM_THREADS"] = str(max(1, int(os.cpu_count() * 0.7)))
os.environ["OPENBLAS_NUM_THREADS"] = str(max(1, int(os.cpu_count() * 0.7)))
cv2.setNumThreads(max(1, int(os.cpu_count() * 0.7)))
try:
    os.nice(10)  # lower priority
except Exception:
    pass

TEMP_DIR = "temp_pages"
CPU_SLEEP = 0.15  # small pause between pages to cap CPU


def process_page(gray, mode="bold"):
    """
    mode:
      'bold'    -> dark bold text, clean diagrams (recommended for print)
      'darker'  -> extra dark, thicker (use if 'bold' still looks light)
      'crisp'   -> sharp thin text (use if text is already thick in source)
    """
    # 1) Normalize lighting (removes scan/background gray)
    #    Divide by a heavily-blurred copy = flat white background
    bg = cv2.medianBlur(gray, 21)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=15)
    norm = cv2.divide(gray, bg, scale=255)

    # 2) Boost contrast so faint gray text becomes near-black
    #    CLAHE = local contrast (keeps diagram detail)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    # 3) Darken midtones via gamma (pulls grays toward black)
    if mode == "darker":
        gamma = 0.55
    elif mode == "crisp":
        gamma = 0.85
    else:  # bold
        gamma = 0.65
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    norm = cv2.LUT(norm, lut)

    # 4) Unsharp mask — sharpens edges BEFORE threshold (text gets darker, not thinner)
    blur = cv2.GaussianBlur(norm, (0, 0), sigmaX=1.2)
    norm = cv2.addWeighted(norm, 1.6, blur, -0.6, 0)

    # 5) Otsu threshold — picks optimal cutoff automatically per page
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 6) Thicken strokes safely
    #    Use CLOSE (dilate then erode) — fills tiny gaps inside letters
    #    Then a single dilate of black = single erode of white
    if mode == "bold":
        kernel = np.ones((2, 2), np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        # one pixel thicker (safe for 300 DPI)
        bw = cv2.erode(bw, kernel, iterations=1)
    elif mode == "darker":
        kernel = np.ones((3, 3), np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        bw = cv2.erode(bw, np.ones((2, 2), np.uint8), iterations=1)
    # 'crisp' -> no morphology, keep edges sharp

    return bw


def convert_pdf(input_path, output_path, dpi=300, mode="bold", chunk_size=1):
    os.makedirs(TEMP_DIR, exist_ok=True)
    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    print(f"Total pages: {page_count} | mode={mode} | dpi={dpi}")

    temp_files = []

    for start in range(1, page_count + 1, chunk_size):
        end = min(start + chunk_size - 1, page_count)
        pages = convert_from_path(
            input_path, dpi=dpi,
            first_page=start, last_page=end,
            grayscale=True, thread_count=1
        )

        for idx, page in enumerate(pages):
            n = start + idx
            gray = np.array(page)
            bw = process_page(gray, mode=mode)

            fname = os.path.join(TEMP_DIR, f"p_{n:05d}.png")
            cv2.imwrite(fname, bw, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            temp_files.append(fname)
            print(f"  page {n}/{page_count}")
            del gray, bw

        del pages
        time.sleep(CPU_SLEEP)  # CPU breather

    print("Assembling PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(temp_files))

    for f in temp_files:
        try: os.remove(f)
        except: pass
    try: os.rmdir(TEMP_DIR)
    except: pass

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

    # Layout
    layout = ask_choice(
        "\nPrint layout?",
        {"1": "One page per side (normal)", "2": "Two pages per side (2-up)"},
        "1"
    )
    # 2-up needs more DPI because pages get scaled down ~70%
    dpi = 300 if layout == "1" else 400

    # Mode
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
        convert_pdf(input_pdf, output_pdf, dpi=dpi, mode=mode, chunk_size=1)
        os.system(f"rclone copy '{output_pdf}' m22:misc/PRINT/bw -P")
    except Exception as e:
        print(f"Error: {e}")
