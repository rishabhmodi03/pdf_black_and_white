import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os

def convert_pdf_to_bw_low_ram(input_path, output_path, dpi=300):
    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    print(f"Total pages to process: {page_count}")

    temp_files = []

    # Process page by page to keep RAM usage constant
    for i in range(1, page_count + 1):
        # Load ONLY one specific page
        pages = convert_from_path(input_path, dpi=dpi, first_page=i, last_page=i)
        if not pages:
            continue

        page = pages[0]

        # Convert to OpenCV format (RGB to BGR)
        open_cv_image = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)

        # Explicitly clear the PIL object
        del page

        # Grayscale and Thresholding
        gray_image = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
        _, bw_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Save to disk
        temp_filename = f"temp_page_{i}.png"
        cv2.imwrite(temp_filename, bw_image)
        temp_files.append(temp_filename)

        print(f"Processed page {i}/{page_count}")

    # Reassemble into a single PDF
    print("Assembling PDF...")
    with open(output_path, "wb") as f:
        # img2pdf is very memory efficient as it doesn't re-encode images
        f.write(img2pdf.convert(temp_files))

    # Cleanup temp files
    for f in temp_files:
        if os.path.exists(f):
            os.remove(f)

    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    input_pdf_file = input("Enter filename (e.g., document.pdf): ")
    output_pdf_file = "bw_" + input_pdf_file

    try:
        convert_pdf_to_bw_low_ram(input_pdf_file, output_pdf_file, dpi=160)
    except Exception as e:
        print(f"An error occurred: {e}")
