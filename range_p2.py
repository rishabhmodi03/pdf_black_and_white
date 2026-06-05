import cv2
import numpy as np
import fitz  # PyMuPDF
import img2pdf
import os
import gc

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
                if start > end:
                    start, end = end, start
                pages.update(range(start, end + 1))
            except ValueError:
                pass
        else:
            try:
                pages.add(int(part))
            except ValueError:
                pass
                
    valid_pages = sorted([p for p in pages if 1 <= p <= max_pages])
    return valid_pages

def extract_and_convert_low_ram(input_path, output_bw_path, output_real_path, page_string, dpi=150):
    print("Opening PDF (Memory-Mapped)...")
    # PyMuPDF maps the file to disk rather than loading it into RAM
    src_doc = fitz.open(input_path)
    page_count = len(src_doc)
    
    requested_pages = parse_page_ranges(page_string, page_count)
    if not requested_pages:
        print("No valid pages selected. Exiting.")
        return

    print(f"Pages to process: {len(requested_pages)}")

    # ==========================================
    # STEP 1: Create the "Real" PDF
    # ==========================================
    print("\nExtracting original pages for the 'real' PDF...")
    # Create a new, empty PDF
    real_doc = fitz.open()
    
    for p in requested_pages:
        # PyMuPDF uses 0-based indexing. insert_pdf copies directly without huge RAM overhead
        real_doc.insert_pdf(src_doc, from_page=p-1, to_page=p-1)
    
    # Save with garbage collection and compression
    real_doc.save(output_real_path, garbage=3, deflate=True)
    real_doc.close()
    print(f"Saved original pages to {output_real_path}")

    # ==========================================
    # STEP 2: Create the "B/W" PDF (1 Page at a time)
    # ==========================================
    print("\nProcessing pages for the B/W PDF...")
    temp_files = []
    
    # Calculate matrix for DPI scaling (PyMuPDF defaults to 72 DPI)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for p in requested_pages:
        # 1. Load ONLY the current page into memory
        page = src_doc.load_page(p - 1)
        
        # 2. Render directly to a grayscale byte map (bypassing RGB conversions saves ~66% RAM)
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)
        
        # 3. Convert bytes directly to NumPy array (zero-copy if possible)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w)

        # 4. Adaptive Thresholding
        bw_image = cv2.adaptiveThreshold(
            img_array,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            31, # Block size
            8   # Constant
        )

        # 5. Save to disk quickly
        temp_filename = f"temp_page_{p}.png"
        cv2.imwrite(temp_filename, bw_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        temp_files.append(temp_filename)
        
        print(f"B/W Processed page {p}")

        # 6. AGGRESSIVE MEMORY CLEANUP
        # Delete variables manually and force Python to reclaim the memory
        del bw_image
        del img_array
        del pix
        del page
        gc.collect() 

    # Close the massive source document before we start assembling the new one
    src_doc.close()
    gc.collect()

    print("\nAssembling B/W PDF...")
    # img2pdf handles a list of file paths perfectly because it streams them off the disk
    with open(output_bw_path, "wb") as f_bw:
        f_bw.write(img2pdf.convert(temp_files))

    # Cleanup temp files
    print("Cleaning up temporary files...")
    for f in temp_files:
        if os.path.exists(f):
            os.remove(f)

    print(f"Done! Saved B/W version to {output_bw_path}")

if __name__ == "__main__":
    input_pdf_file = input("Enter filename (e.g., document.pdf): ")
    pages_input = input("Enter pages to extract (e.g., 1, 2-5, 8): ")

    out_bw_file = "bw_" + input_pdf_file
    out_real_file = "real_" + input_pdf_file

    try:
        # DPI of 150 is a good sweet spot for readability vs RAM. 
        # If it still crashes, drop this to 100 or 120.
        extract_and_convert_low_ram(input_pdf_file, out_bw_file, out_real_file, pages_input, dpi=150)
    except Exception as e:
        print(f"An error occurred: {e}")
