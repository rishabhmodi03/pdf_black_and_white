import gc
from pathlib import Path
import cv2
import img2pdf
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path


def convert_pdf_to_bw_low_ram(
    input_path: str, output_path: str, dpi: int = 160
):
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file '{input_path}' does not exist.")

    # Get metadata to find the page count safely
    info = pdfinfo_from_path(str(input_file))
    page_count = info["Pages"]
    print(f"Total pages to process: {page_count}")

    # Store image bytes in-memory instead of creating temp files on disk
    processed_pdf_pages = []

    # Process page by page to keep RAM usage constant
    for i in range(1, page_count + 1):
        # Load ONLY one specific page
        pages = convert_from_path(
            str(input_file), dpi=dpi, first_page=i, last_page=i
        )
        if not pages:
            print(f"Warning: Could not read page {i}. Skipping.")
            continue

        page = pages[0]

        # Convert to OpenCV format (RGB to BGR)
        open_cv_image = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

        # Grayscale and Otsu's Thresholding
        gray_image = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        _, bw_image = cv2.threshold(
            gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Encode image directly to PNG bytes in memory
        success, encoded_img = cv2.imencode(".png", bw_image)
        if success:
            processed_pdf_pages.append(encoded_img.tobytes())

        print(f"Processed page {i}/{page_count}")

        # Explicitly clear memory and force garbage collection
        del page, open_cv_image, gray_image, bw_image, pages
        gc.collect()

    if not processed_pdf_pages:
        print("Error: No pages were successfully processed.")
        return

    # Reassemble into a single PDF
    print("Assembling PDF...")
    output_file = Path(output_path)
    with open(output_file, "wb") as f:
        # img2pdf handles memory bytes elegantly without re-encoding
        f.write(img2pdf.convert(processed_pdf_pages))

    print(f"Done! Saved to {output_file.resolve()}")


if __name__ == "__main__":
    user_input = input("Enter filename (e.g., document.pdf): ").strip()

    # Normalize filename string
    input_pdf_file = (
        user_input
        if user_input.lower().endswith(".pdf")
        else f"{user_input}.pdf"
    )
    output_pdf_file = f"bw_{input_pdf_file}"

    try:
        # Dropped default DPI slightly for better balance of speed/RAM/quality
        convert_pdf_to_bw_low_ram(input_pdf_file, output_pdf_file, dpi=300)
    except Exception as e:
        print(f"\nAn error occurred: {e}")
