Recommended settings


1. Best general option for printed notes


This keeps images usable and makes text darker:



python pdf_print_cleaner.py notes.pdf notes_print.pdf --mode soft --dpi 300


2. If your mobile print makes black text too gray


Make text darker:



python pdf_print_cleaner.py notes.pdf notes_print.pdf --mode soft --black-point 100 --white-point 230 --contrast 1.8 --dpi 300


3. For 2 pages on one side


python pdf_print_cleaner.py notes.pdf notes_2up.pdf --mode soft --dpi 300 --nup 2 --layout horizontal


If your pages are landscape or wide, try vertical:



python pdf_print_cleaner.py notes.pdf notes_2up.pdf --mode soft --dpi 300 --nup 2 --layout vertical


4. For pure black and white


python pdf_print_cleaner.py notes.pdf notes_bw.pdf --mode bw --threshold 175 --dpi 300


If too much becomes black:



python pdf_print_cleaner.py notes.pdf notes_bw.pdf --mode bw --threshold 155 --dpi 300


If text is still light or broken:



python pdf_print_cleaner.py notes.pdf notes_bw.pdf --mode bw --threshold 190 --dpi 300


5. If the PDF is scanned or photographed notes


python pdf_print_cleaner.py notes.pdf notes_adaptive.pdf --mode adaptive --dpi 300


If it becomes too black/noisy:



python pdf_print_cleaner.py notes.pdf notes_adaptive.pdf --mode adaptive --adaptive-c 15 --block-size 45 --dpi 300


For low RAM / slow phone or laptop


Use 200 DPI instead of 300:



python pdf_print_cleaner.py notes.pdf notes_print.pdf --mode soft --dpi 200


For normal text, 200 DPI is often enough.

For small text and 2-pages-per-sheet, 300 DPI is better.



Important note


This script rasterizes the PDF pages. That means the final PDF will contain images of each page, not selectable text. For printing, that is usually fine and often more reliable, especially when you want consistent black output from mobile printing.










