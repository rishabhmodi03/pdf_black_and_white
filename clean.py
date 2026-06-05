import subprocess
import os
import platform

def convert_pdf_to_vector_grayscale(input_path, output_path):
    print(f"Processing '{input_path}'...")
    
    # Determine the correct Ghostscript command based on your Operating System
    system = platform.system()
    if system == "Windows":
        # Usually gswin64c is the command line version of Ghostscript on 64-bit Windows
        gs_command = "gswin64c" 
    else:
        # Mac and Linux use 'gs'
        gs_command = "gs"

    # The Ghostscript command arguments
    # These settings preserve vector smoothness while forcing the color space to Grayscale
    args = [
        gs_command,
        "-sDEVICE=pdfwrite",                 # Output a PDF
        "-sColorConversionStrategy=Gray",    # Force conversion to Grayscale
        "-dProcessColorModel=/DeviceGray",   # Strip RGB/CMYK profiles
        "-dCompatibilityLevel=1.4",          # Ensure high compatibility
        "-dNOPAUSE",                         # Don't pause between pages
        "-dBATCH",                           # Exit after processing
        f"-sOutputFile={output_path}",       # Output file path
        input_path                           # Input file path
    ]

    try:
        # Run the command silently
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Success! Vector grayscale PDF saved to: {output_path}")
        
    except FileNotFoundError:
        print("Error: Ghostscript is not installed or not added to your system PATH.")
        if system == "Windows":
            print("Please install Ghostscript from https://ghostscript.com/releases/gsdnld.html")
            print("Make sure to add 'C:\\Program Files\\gs\\gs[VERSION]\\bin' to your Environment Variables.")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while processing the PDF: {e}")

if __name__ == "__main__":
    input_file = "Ind AS 21 03 : Class Notes.pdf" #input("Enter filename (e.g., clean_document.pdf): ")
    output_file = "smooth_print_" + input_file
    
    if os.path.exists(input_file):
        convert_pdf_to_vector_grayscale(input_file, output_file)
    else:
        print("File not found. Please check the name and try again.")
