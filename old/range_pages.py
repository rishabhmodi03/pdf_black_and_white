import cv2
import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
import img2pdf
import os
from pypdf import PdfReader, PdfWriter  # Added to extract original PDF pages intact

def parse_page_ranges(page_string, max_pages):
    """Parses a string like '1, 2-4, 7' into a sorted list of unique integers."""
    pages = set()
    for part in page_string.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            try:
                start, end = map(int, part.split('-'))
                # Ensure start is less than or equal to end
                if start > end:
                    start, end = end, start
                pages.update(range(start, end + 1))
            except ValueError:
                print(f"Warning: Ignored invalid range '{part}'")
        else:
            try:
                pages.add(int(part))
            except ValueError:
                print(f"Warning: Ignored invalid page '{part}'")
                
    # Filter out pages that are out of bounds and sort them chronologically
    valid_pages = sorted([p for p in pages if 1 <= p <= max_pages])
    return valid_pages

def get_contiguous_ranges(pages):
    """Converts a list of discrete pages [1, 2, 3, 5, 7, 8] into ranges [(1,3), (5,5), (7,8)]"""
    ranges = []
    if not pages:
        return ranges
    start = pages[0]
    end = pages[0]
    for p in pages[1:]:
        if p == end + 1:
            end = p
        else:
            ranges.append((start, end))
            start = p
            end = p
    ranges.append((start, end))
    return ranges

def extract_and_convert(input_path, output_bw_path, output_real_path, page_string, dpi=160):
    # Get metadata to find the total page count safely
    info = pdfinfo_from_path(input_path)
    page_count = info["Pages"]
    
    # Parse the user's requested pages
    requested_pages = parse_page_ranges(page_string, page_count)
    if not requested_pages:
        print("No valid pages selected. Exiting.")
        return

    print(f"Pages to process: {requested_pages}")

    # ==========================================
    # STEP 1: Create the "Real" (Original) PDF
    # ==========================================
    print("Extracting original pages for the 'real' PDF...")
    reader = PdfReader(input_path)
    writer = PdfWriter()

    for p in requested_pages:
        # pypdf uses 0-based indexing, so subtract 1 from the actual page number
        writer.add_page(reader.pages[p - 1])

    with open(output_real_path, "wb") as f_real:
        writer.write(f_real)
    print(f"Saved original pages to {output_real_path}")

    # ==========================================
    # STEP 2: Create the "B/W" Optimized PDF
    # ==========================================
    print("\nProcessing pages for the B/W PDF...")
    temp_files = []
    
    # We group the selected pages into contiguous chunks (e.g. 1-3, 5-5)
    # This keeps Poppler/pdf2image running efficiently without restarting on every single page
    ranges = get_contiguous_ranges(requested_pages)

    for start_page, end_page in ranges:
        # Extract directly as grayscale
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
                31,  # Block size (must be odd). Increase if text is very thick.
                8    # Constant subtracted from local mean.
            )

            # Save to disk with minimal PNG compression for faster CPU write times
            temp_filename = f"temp_page_{actual_page_num}.png"
            cv2.imwrite(temp_filename, bw_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            temp_files.append(temp_filename)

            print(f"B/W Processed page {actual_page_num}")

        # Explicitly clear the chunk from memory
        del pages

    # Reassemble into a single B/W PDF
    print("\nAssembling B/W PDF...")
    with open(output_bw_path, "wb") as f_bw:
        f_bw.write(img2pdf.convert(temp_files))

    # Cleanup temp files
    for f in temp_files:
        if os.path.exists(f):
            os.remove(f)

    print(f"Done! Saved B/W version to {output_bw_path}")


if __name__ == "__main__":
    input_pdf_file = input("Enter filename (e.g., document.pdf): ")
    pages_input = input("Enter pages to extract (e.g., 1, 2-5, 8): ")

    out_bw_file = "pdfs/bw_" + input_pdf_file
    out_real_file = "pdfs/real_" + input_pdf_file

    try:
        extract_and_convert(input_pdf_file, out_bw_file, out_real_file, pages_input, dpi=150)
    except Exception as e:
        print(f"An error occurred: {e}")
