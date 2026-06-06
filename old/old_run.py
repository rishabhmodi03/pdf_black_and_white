import cv2,os
import numpy as np
from pdf2image import convert_from_path
import img2pdf

def convert_pdf_to_bw(input_path, output_path, dpi=300):
    # 1. Convert PDF pages to PIL images
    print("Converting PDF to images...")
    pages = convert_from_path(input_path, dpi=dpi)

    processed_images = []

    for i, page in enumerate(pages):
        # 2. Convert PIL to OpenCV format (BGR)
        open_cv_image = np.array(page)
        open_cv_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2BGR)

        # 3. Convert to Grayscale
        gray_image = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)

        # 4. Apply Otsu's Thresholding for true Black and White
        # Change cv2.THRESH_OTSU to cv2.ADAPTIVE_THRESH_GAUSSIAN_C for uneven lighting
        _, bw_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. Save temporarily to reassemble
        temp_filename = f"temp_page_{i}.png"
        cv2.imwrite(temp_filename, bw_image)
        processed_images.append(temp_filename)
        print(f"Processed page {i+1}")

    # 6. Reassemble into a single PDF
    print("Saving to B&W PDF...")
    with open(output_path, "wb") as f:
        f.write(img2pdf.convert(processed_images))
    os.system("rm -rf temp_page*")
    # Cleanup (Optional: remove temp files here)
    print("Done!")

# Usage
input_file=input("file: ")
print(input_file)
convert_pdf_to_bw(input_file, "bw_"+input_file)
