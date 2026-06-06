# pip install pymupdf pillow numpy

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageStat


def auto_detect_pdf_settings(
    pdf_path,
    sample_pages=5,
    sample_dpi=72,
    prefer_nup=None,
    target="notes"
):
    """
    Analyze a PDF and return recommended print-cleaning settings.

    Parameters
    ----------
    pdf_path : str
        Input PDF path.

    sample_pages : int
        Number of pages to sample. Keeps RAM and CPU low.

    sample_dpi : int
        Low DPI used only for analysis, not final output.

    prefer_nup : int | None
        If user wants to force 1-page-per-side or 2-page-per-side.
        Use None to let function recommend.

    target : str
        "notes", "text", "images", or "mixed".
        - notes: good default for study PDFs
        - text: stronger black text
        - images: preserve images better
        - mixed: balance text and images

    Returns
    -------
    dict
        Recommended settings for your converter.
    """

    doc = fitz.open(pdf_path)
    page_count = len(doc)

    if page_count == 0:
        doc.close()
        raise ValueError("PDF has no pages.")

    # Pick pages across the document, not only first pages.
    if page_count <= sample_pages:
        indices = list(range(page_count))
    else:
        indices = np.linspace(0, page_count - 1, sample_pages, dtype=int).tolist()

    zoom = sample_dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    brightness_values = []
    contrast_values = []
    dark_pixel_ratios = []
    midtone_ratios = []
    edge_density_values = []
    colorfulness_values = []
    text_coverage_scores = []
    image_area_ratios = []

    total_text_chars = 0
    total_image_blocks = 0
    total_blocks = 0

    for page_index in indices:
        page = doc[page_index]

        # Text/image structural analysis from PDF itself
        text = page.get_text("text") or ""
        total_text_chars += len(text.strip())

        blocks = page.get_text("dict").get("blocks", [])
        page_area = float(page.rect.width * page.rect.height) or 1.0

        image_area = 0.0
        page_text_blocks = 0
        page_image_blocks = 0

        for block in blocks:
            total_blocks += 1

            # type 0 = text, type 1 = image in PyMuPDF
            if block.get("type") == 0:
                page_text_blocks += 1
            elif block.get("type") == 1:
                page_image_blocks += 1
                bbox = block.get("bbox")
                if bbox:
                    x0, y0, x1, y1 = bbox
                    image_area += max(0, x1 - x0) * max(0, y1 - y0)

        total_image_blocks += page_image_blocks
        image_area_ratios.append(min(1.0, image_area / page_area))

        if page_text_blocks + page_image_blocks > 0:
            text_coverage_scores.append(
                page_text_blocks / max(1, page_text_blocks + page_image_blocks)
            )

        # Raster analysis at low DPI
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        arr = np.asarray(img).astype(np.uint8)

        # Grayscale luminance
        gray = (
            0.299 * arr[:, :, 0] +
            0.587 * arr[:, :, 1] +
            0.114 * arr[:, :, 2]
        ).astype(np.uint8)

        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        # Dark pixels likely text/ink
        dark_ratio = float(np.mean(gray < 80))

        # Midtone pixels are often gray text, photos, shadows, antialiasing
        midtone_ratio = float(np.mean((gray >= 80) & (gray <= 210)))

        # Simple colorfulness measure.
        # High value means images/color diagrams exist.
        r = arr[:, :, 0].astype(np.int16)
        g = arr[:, :, 1].astype(np.int16)
        b = arr[:, :, 2].astype(np.int16)

        rg = np.abs(r - g)
        yb = np.abs(0.5 * (r + g) - b)
        colorfulness = float(np.mean(rg) + np.mean(yb))

        # Cheap edge estimate.
        # Lots of edges usually means text-heavy or line-art.
        gx = np.abs(np.diff(gray.astype(np.int16), axis=1))
        gy = np.abs(np.diff(gray.astype(np.int16), axis=0))
        edge_density = float(
            0.5 * np.mean(gx > 25) +
            0.5 * np.mean(gy > 25)
        )

        brightness_values.append(brightness)
        contrast_values.append(contrast)
        dark_pixel_ratios.append(dark_ratio)
        midtone_ratios.append(midtone_ratio)
        colorfulness_values.append(colorfulness)
        edge_density_values.append(edge_density)

    doc.close()

    avg_brightness = float(np.mean(brightness_values))
    avg_contrast = float(np.mean(contrast_values))
    avg_dark_ratio = float(np.mean(dark_pixel_ratios))
    avg_midtone_ratio = float(np.mean(midtone_ratios))
    avg_colorfulness = float(np.mean(colorfulness_values))
    avg_edge_density = float(np.mean(edge_density_values))
    avg_text_coverage = float(np.mean(text_coverage_scores)) if text_coverage_scores else 0.0
    avg_image_area_ratio = float(np.mean(image_area_ratios)) if image_area_ratios else 0.0

    has_extractable_text = total_text_chars > 100
    image_heavy = avg_image_area_ratio > 0.25 or total_image_blocks > len(indices)
    color_or_photo_heavy = avg_colorfulness > 18 or avg_midtone_ratio > 0.35
    likely_scanned = not has_extractable_text and avg_midtone_ratio > 0.20
    text_heavy = has_extractable_text and avg_text_coverage > 0.55 and avg_image_area_ratio < 0.20

    # Base recommendation
    settings = {
        "mode": "soft",
        "dpi": 300,
        "threshold": 180,
        "contrast": 1.35,
        "brightness": 1.00,
        "gamma": 1.00,
        "sharpen": 0.60,
        "denoise": False,
        "nup": 1,
        "page_background": "white",
        "preserve_images": True,
        "reason": []
    }

    # Decide mode
    if target == "images":
        settings["mode"] = "soft"
        settings["contrast"] = 1.20
        settings["sharpen"] = 0.35
        settings["threshold"] = 175
        settings["preserve_images"] = True
        settings["reason"].append("Target is image preservation.")

    elif target == "text":
        if image_heavy or color_or_photo_heavy:
            settings["mode"] = "soft"
            settings["contrast"] = 1.45
            settings["sharpen"] = 0.70
            settings["threshold"] = 185
            settings["reason"].append("Text target, but images detected, using strong soft mode.")
        else:
            settings["mode"] = "bw"
            settings["contrast"] = 1.50
            settings["sharpen"] = 0.75
            settings["threshold"] = 185
            settings["preserve_images"] = False
            settings["reason"].append("Mostly text PDF, pure black-white should work.")

    else:
        # notes or mixed
        if likely_scanned:
            settings["mode"] = "adaptive"
            settings["dpi"] = 300
            settings["threshold"] = 180
            settings["contrast"] = 1.40
            settings["sharpen"] = 0.50
            settings["denoise"] = True
            settings["reason"].append("PDF looks scanned/image-based, adaptive mode recommended.")

        elif text_heavy and not color_or_photo_heavy:
            settings["mode"] = "soft"
            settings["dpi"] = 300
            settings["threshold"] = 185
            settings["contrast"] = 1.45
            settings["sharpen"] = 0.65
            settings["reason"].append("Mostly text/notes, using dark soft grayscale for readability.")

        elif image_heavy or color_or_photo_heavy:
            settings["mode"] = "soft"
            settings["dpi"] = 300
            settings["threshold"] = 175
            settings["contrast"] = 1.25
            settings["sharpen"] = 0.40
            settings["preserve_images"] = True
            settings["reason"].append("Images/photos detected, avoiding harsh black-white conversion.")

        else:
            settings["mode"] = "soft"
            settings["dpi"] = 300
            settings["threshold"] = 180
            settings["contrast"] = 1.35
            settings["sharpen"] = 0.55
            settings["reason"].append("Balanced document, using general print-friendly soft mode.")

    # Adjust for dull/light documents
    if avg_brightness > 225 and avg_dark_ratio < 0.04:
        settings["contrast"] += 0.15
        settings["threshold"] += 5
        settings["reason"].append("Document appears light/dull, increasing contrast and threshold.")

    # Adjust for dark/background-heavy pages
    if avg_brightness < 180 or avg_dark_ratio > 0.25:
        settings["contrast"] = max(1.10, settings["contrast"] - 0.15)
        settings["threshold"] = max(160, settings["threshold"] - 10)
        settings["reason"].append("Document has dark areas/backgrounds, reducing aggressiveness.")

    # Sharpness tuning
    # Too much sharpness can make 2-pages-on-1-sheet harsh.
    if avg_edge_density > 0.18:
        settings["sharpen"] = max(0.30, settings["sharpen"] - 0.15)
        settings["reason"].append("High edge density detected, reducing sharpening to avoid harsh text.")

    # N-up recommendation
    if prefer_nup in (1, 2):
        settings["nup"] = prefer_nup
        settings["reason"].append(f"Using user-preferred nup={prefer_nup}.")
    else:
        # Auto recommendation:
        # If pages are text-heavy and simple, 2-up is usually okay.
        # If image-heavy/scanned, 1-up is safer.
        if text_heavy and not likely_scanned and avg_image_area_ratio < 0.15:
            settings["nup"] = 2
            settings["reason"].append("Text-heavy clean PDF, 2 pages per side should be readable.")
        else:
            settings["nup"] = 1
            settings["reason"].append("Keeping 1 page per side for readability.")

    # DPI adjustment for 2-up
    if settings["nup"] == 2:
        settings["dpi"] = max(settings["dpi"], 300)

        # For 2-up, avoid too much sharpening.
        settings["sharpen"] = min(settings["sharpen"], 0.55)

        # Make text darker but not razor-sharp.
        settings["contrast"] = max(settings["contrast"], 1.35)

        settings["reason"].append("For 2-up printing, keeping DPI high and sharpening moderate.")

    # Clamp values
    settings["threshold"] = int(max(120, min(220, settings["threshold"])))
    settings["contrast"] = round(float(max(0.80, min(2.20, settings["contrast"]))), 2)
    settings["brightness"] = round(float(max(0.70, min(1.30, settings["brightness"]))), 2)
    settings["gamma"] = round(float(max(0.60, min(1.60, settings["gamma"]))), 2)
    settings["sharpen"] = round(float(max(0.00, min(1.20, settings["sharpen"]))), 2)

    # Add analysis details for debugging/logging
    settings["analysis"] = {
        "page_count": page_count,
        "sampled_pages": indices,
        "avg_brightness": round(avg_brightness, 2),
        "avg_contrast": round(avg_contrast, 2),
        "avg_dark_pixel_ratio": round(avg_dark_ratio, 4),
        "avg_midtone_ratio": round(avg_midtone_ratio, 4),
        "avg_colorfulness": round(avg_colorfulness, 2),
        "avg_edge_density": round(avg_edge_density, 4),
        "has_extractable_text": has_extractable_text,
        "image_heavy": image_heavy,
        "color_or_photo_heavy": color_or_photo_heavy,
        "likely_scanned": likely_scanned,
        "text_heavy": text_heavy,
        "avg_image_area_ratio": round(avg_image_area_ratio, 4),
        "avg_text_coverage": round(avg_text_coverage, 4),
    }

    return settings
















settings = auto_detect_pdf_settings(
    "input.pdf",
    sample_pages=5,
    prefer_nup=None,
    target="notes"
)

print(settings)


Example output:



{
    "mode": "soft",
    "dpi": 300,
    "threshold": 185,
    "contrast": 1.45,
    "brightness": 1.0,
    "gamma": 1.0,
    "sharpen": 0.55,
    "denoise": False,
    "nup": 2,
    "page_background": "white",
    "preserve_images": True,
    "reason": [
        "Mostly text/notes, using dark soft grayscale for readability.",
        "Text-heavy clean PDF, 2 pages per side should be readable.",
        "For 2-up printing, keeping DPI high and sharpening moderate."
    ],
    "analysis": {
        ...
    }
}


How you would connect it to your main script


If your converter currently takes arguments like:



convert_pdf(
    input_pdf,
    output_pdf,
    mode="soft",
    dpi=300,
    threshold=180,
    contrast=1.3,
    sharpen=0.5,
    nup=1
)


Then use:



settings = auto_detect_pdf_settings("input.pdf", target="notes")

convert_pdf(
    "input.pdf",
    "output.pdf",
    mode=settings["mode"],
    dpi=settings["dpi"],
    threshold=settings["threshold"],
    contrast=settings["contrast"],
    brightness=settings["brightness"],
    gamma=settings["gamma"],
    sharpen=settings["sharpen"],
    denoise=settings["denoise"],
    nup=settings["nup"]
)


For your exact use case, I would usually call it like this:



settings = auto_detect_pdf_settings(
    "input.pdf",
    sample_pages=5,
    target="notes"
)


And if you already know you want 2 pages on one side:



settings = auto_detect_pdf_settings(
    "input.pdf",
    sample_pages=5,
    target="notes",
    prefer_nup=2
)

