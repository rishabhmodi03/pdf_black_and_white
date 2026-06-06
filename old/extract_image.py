from pypdf import PdfReader, PdfWriter

def extract_page(input_pdf_path, output_pdf_path, page_number):
    """
    Extracts a specific page from a PDF.
    
    :param input_pdf_path: Path to the source PDF
    :param output_pdf_path: Path where the extracted page will be saved
    :param page_number: The page index to extract (0-indexed)
    """
    try:
        reader = PdfReader(input_pdf_path)
        writer = PdfWriter()

        # Check if the page number is within the valid range
        if 0 <= page_number < len(reader.pages):
            writer.add_page(reader.pages[page_number])

            with open(output_pdf_path, "wb") as output_file:
                writer.write(output_file)
            print(f"Successfully extracted page {page_number + 1} to {output_pdf_path}")
        else:
            print(f"Error: Page number {page_number + 1} does not exist.")

    except Exception as e:
        print(f"An error occurred: {e}")

# Usage Example:
# Extracts the 1st page (index 0) from 'source.pdf' and saves it as 'page1.pdf'
extract_page(input("file_nameL "), "page1.pdf", int(input("page_no: ")))
