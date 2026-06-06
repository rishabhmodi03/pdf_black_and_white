import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os

def convert_pdf_to_bw_optimized(input_path, output_path, dpi=160, chunk_size=5):
    # Get metadata to find the page count safely
    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    print(f"Total pages to process: {page_count}")

    temp_files = []

    # Process in chunks. This drastically reduces CPU overhead from restarting
    # Poppler on every single page, while keeping RAM usage very low.
    for start_page in range(1, page_count + 1, chunk_size):
        end_page = min(start_page + chunk_size - 1, page_count)

        # Extract directly as grayscale to save memory and skip OpenCV color conversions
        pages = convert_from_path(
            input_path, 
            dpi=dpi, 
            first_page=start_page, 
            last_page=end_page, 
            grayscale=True
        )

        for idx, page in enumerate(pages):
            actual_page_num = start_page + idx
            
            # Convert directly to NumPy array (already grayscale)
            gray_image = np.array(page)
            
            # ADAPTIVE THRESHOLDING
            bw_image = cv2.adaptiveThreshold(
                gray_image,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C, 
                cv2.THRESH_BINARY,
                31,  
                8   
            )

            # --- NEW CODE: BOLD THE TEXT ---
            # Create a matrix (kernel) to dictate how much to thicken the text.
            # A 3x3 kernel is a good starting point for 600 DPI.
            kernel = np.ones((3, 3), np.uint8)
            
            # Erode the white background, which expands the black text
            bw_image = cv2.erode(bw_image, kernel, iterations=1)
            # -------------------------------

            # Save to disk with minimal PNG compression for faster CPU write times
            temp_filename = f"temp_page_{actual_page_num}.png"
            cv2.imwrite(temp_filename, bw_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            temp_files.append(temp_filename)
            
            print(f"Processed page {actual_page_num}/{page_count}")

        del pages

    # Reassemble into a single PDF
    print("Assembling PDF...")
    with open(output_path, "wb") as f:
        # img2pdf remains highly efficient
        f.write(img2pdf.convert(temp_files))

    # Cleanup temp files
    for f in temp_files:
        if os.path.exists(f):
            os.remove(f)

    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    os.system("rclone ls m22:misc/PRINT")
    input_pdf_file = input("Enter filename (e.g., document.pdf): ")
    output_pdf_file = "pdfs/bw_" + input_pdf_file
    os.system(f"rclone copy m22:misc/PRINT/'{input_pdf_file}' . -P")
    try:
        # A chunk size of 5-10 offers the best balance of speed and low RAM
        convert_pdf_to_bw_optimized(input_pdf_file, output_pdf_file, dpi=300, chunk_size=1)
    except Exception as e:
        print(f"An error occurred: {e}")
    os.system(f"rclone copy '{output_pdf_file}' m22:misc/PRINT/bw -P")
