import argparse
import os
import sys
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import img2pdf
from tqdm import tqdm


def apply_gamma(img, gamma):
    """
    Apply gamma correction to an 8-bit grayscale image.
    gamma < 1 brightens, gamma > 1 darkens midtones.
    """
    if gamma == 1.0:
        return img

    lut = []
    inv = 1.0 / gamma
    for i in range(256):
        lut.append(int((i / 255.0) ** inv * 255))
    return img.point(lut)


def clean_soft(
    img,
    contrast=1.65,
    black_point=85,
    white_point=225,
    gamma=1.10,
    slight_smooth=True,
):
    """
    High contrast grayscale mode.

    Good default for PDFs with text and images.
    It makes text darker and backgrounds cleaner without destroying images
    as much as pure threshold black/white.

    black_point:
        Pixels darker than this become black.
    white_point:
        Pixels brighter than this become white.
    """

    img = img.convert("L")

    # Normalize contrast first.
    img = ImageOps.autocontrast(img, cutoff=1)

    # Increase contrast.
    img = ImageEnhance.Contrast(img).enhance(contrast)

    # Gamma adjustment.
    img = apply_gamma(img, gamma)

    # Custom levels: push darks to black and lights to white.
    if white_point <= black_point:
        raise ValueError("white_point must be greater than black_point")

    scale = 255.0 / (white_point - black_point)

    def levels(p):
        if p <= black_point:
            return 0
        if p >= white_point:
            return 255
        return int((p - black_point) * scale)

    img = img.point(levels)

    # Very small smoothing can make downscaled 2-up text less harsh.
    # Do not overdo this.
    if slight_smooth:
        img = img.filter(ImageFilter.SMOOTH_MORE)

    return img.convert("RGB")


def clean_bw(img, threshold=175, dither=False, slight_smooth=False):
    """
    Pure black and white mode.

    Best when you want solid black text and white background.
    Can be harsher on images.
    """

    img = img.convert("L")
    img = ImageOps.autocontrast(img, cutoff=1)

    if slight_smooth:
        img = img.filter(ImageFilter.SMOOTH)

    if dither:
        # Dither keeps some image detail, but text edges can look noisy.
        img = img.convert("1")
    else:
        img = img.point(lambda p: 255 if p > threshold else 0, mode="1")

    return img.convert("RGB")


def clean_adaptive(img, block_size=35, c=11):
    """
    Adaptive threshold mode.

    Useful for scanned pages, uneven lighting, or photographed notes.
    Requires opencv-python.

    block_size must be odd and greater than 1.
    """

    try:
        import cv2
        import numpy as np
    except ImportError:
        raise RuntimeError(
            "Adaptive mode requires OpenCV. Install it with:\n"
            "pip install opencv-python"
        )

    if block_size % 2 == 0:
        block_size += 1
    if block_size < 3:
        block_size = 3

    gray = img.convert("L")
    gray_np = np.array(gray)

    # Slight blur helps avoid tiny noise dots.
    gray_np = cv2.GaussianBlur(gray_np, (3, 3), 0)

    result = cv2.adaptiveThreshold(
        gray_np,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )

    return Image.fromarray(result).convert("RGB")


def render_pdf_page(doc, page_index, dpi):
    """
    Render one PDF page to a PIL image.
    This processes one page at a time to reduce RAM use.
    """

    page = doc.load_page(page_index)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=matrix, alpha=False)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img


def fit_image_to_box(img, box_w, box_h, background="white"):
    """
    Resize image to fit inside a box while preserving aspect ratio.
    Returns a new image exactly box_w x box_h with white padding.
    """

    img_w, img_h = img.size
    scale = min(box_w / img_w, box_h / img_h)

    new_w = max(1, int(img_w * scale))
    new_h = max(1, int(img_h * scale))

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (box_w, box_h), background)
    x = (box_w - new_w) // 2
    y = (box_h - new_h) // 2
    canvas.paste(resized, (x, y))

    return canvas


def make_nup_sheet(images, nup=1, layout="horizontal", padding=30, background="white"):
    """
    Combine 1 or 2 processed page images into one sheet image.

    nup=1:
        returns the image as-is.

    nup=2 horizontal:
        two pages side by side.

    nup=2 vertical:
        two pages stacked top/bottom.
    """

    if nup == 1:
        return images[0]

    if nup != 2:
        raise ValueError("Only --nup 1 or --nup 2 are supported in this script.")

    if len(images) == 1:
        images = [images[0], None]

    img1 = images[0]
    img2 = images[1]

    if img2 is None:
        img2 = Image.new("RGB", img1.size, background)

    w1, h1 = img1.size
    w2, h2 = img2.size

    if layout == "horizontal":
        box_w = max(w1, w2)
        box_h = max(h1, h2)

        sheet_w = box_w * 2 + padding * 3
        sheet_h = box_h + padding * 2

        sheet = Image.new("RGB", (sheet_w, sheet_h), background)

        left = fit_image_to_box(img1, box_w, box_h, background)
        right = fit_image_to_box(img2, box_w, box_h, background)

        sheet.paste(left, (padding, padding))
        sheet.paste(right, (padding * 2 + box_w, padding))

    elif layout == "vertical":
        box_w = max(w1, w2)
        box_h = max(h1, h2)

        sheet_w = box_w + padding * 2
        sheet_h = box_h * 2 + padding * 3

        sheet = Image.new("RGB", (sheet_w, sheet_h), background)

        top = fit_image_to_box(img1, box_w, box_h, background)
        bottom = fit_image_to_box(img2, box_w, box_h, background)

        sheet.paste(top, (padding, padding))
        sheet.paste(bottom, (padding, padding * 2 + box_h))

    else:
        raise ValueError("layout must be horizontal or vertical")

    return sheet


def process_image(img, args):
    if args.mode == "soft":
        return clean_soft(
            img,
            contrast=args.contrast,
            black_point=args.black_point,
            white_point=args.white_point,
            gamma=args.gamma,
            slight_smooth=not args.no_smooth,
        )

    if args.mode == "bw":
        return clean_bw(
            img,
            threshold=args.threshold,
            dither=args.dither,
            slight_smooth=not args.no_smooth,
        )

    if args.mode == "adaptive":
        return clean_adaptive(
            img,
            block_size=args.block_size,
            c=args.adaptive_c,
        )

    raise ValueError(f"Unknown mode: {args.mode}")


def save_sheet_image(img, path, image_format="jpeg", jpeg_quality=92):
    """
    Save processed page/sheet image to disk.
    JPEG keeps output PDF smaller.
    PNG is lossless but much larger.
    """

    image_format = image_format.lower()

    if image_format == "jpeg" or image_format == "jpg":
        img.save(
            path,
            "JPEG",
            quality=jpeg_quality,
            optimize=True,
            progressive=False,
        )
    elif image_format == "png":
        img.save(path, "PNG", optimize=True)
    else:
        raise ValueError("image_format must be jpeg or png")


def convert_pdf(args):
    input_pdf = Path(args.input)
    output_pdf = Path(args.output)

    if not input_pdf.exists():
        raise FileNotFoundError(f"Input PDF not found: {input_pdf}")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    temp_dir_obj = tempfile.TemporaryDirectory(prefix="pdf_print_cleaner_")
    temp_dir = Path(temp_dir_obj.name)

    temp_images = []

    try:
        doc = fitz.open(str(input_pdf))
        total_pages = doc.page_count

        if total_pages == 0:
            raise RuntimeError("Input PDF has no pages.")

        page_indexes = list(range(total_pages))

        if args.nup == 1:
            groups = [[i] for i in page_indexes]
        else:
            groups = [page_indexes[i:i + 2] for i in range(0, total_pages, 2)]

        for sheet_num, group in enumerate(tqdm(groups, desc="Processing"), start=1):
            processed_pages = []

            for page_index in group:
                rendered = render_pdf_page(doc, page_index, args.dpi)
                cleaned = process_image(rendered, args)

                # Drop reference as early as possible.
                del rendered

                processed_pages.append(cleaned)

            sheet = make_nup_sheet(
                processed_pages,
                nup=args.nup,
                layout=args.layout,
                padding=args.padding,
                background="white",
            )

            for p in processed_pages:
                del p

            ext = "jpg" if args.image_format.lower() in ["jpeg", "jpg"] else "png"
            img_path = temp_dir / f"sheet_{sheet_num:06d}.{ext}"
            print("img_path",img_path)
            save_sheet_image(
                sheet,
                img_path,
                image_format=args.image_format,
                jpeg_quality=args.jpeg_quality,
            )

            del sheet

            temp_images.append(str(img_path))

        doc.close()

        print("Building final PDF...")

        # img2pdf reads image files from disk and writes one final PDF.
        # This avoids keeping all processed page images in RAM.
        with open(output_pdf, "wb") as f:
            f.write(img2pdf.convert(temp_images))

        print(f"Done: {output_pdf}")

    finally:
        temp_dir_obj.cleanup()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Convert PDF to print-friendly black/white or high-contrast grayscale PDF."
    )

    parser.add_argument("input", help="Input PDF path")
    parser.add_argument("output", help="Output PDF path")

    parser.add_argument(
        "--mode",
        choices=["soft", "bw", "adaptive"],
        default="soft",
        help=(
            "soft = high contrast grayscale, best general option. "
            "bw = pure black/white. "
            "adaptive = adaptive threshold for scans/photos."
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Render DPI. 300 is good for printing. Use 200 if low RAM/CPU.",
    )

    parser.add_argument(
        "--nup",
        type=int,
        choices=[1, 2],
        default=1,
        help="Pages per output sheet. Use 2 for two pages on one side.",
    )

    parser.add_argument(
        "--layout",
        choices=["horizontal", "vertical"],
        default="horizontal",
        help="Layout when --nup 2 is used.",
    )

    parser.add_argument(
        "--padding",
        type=int,
        default=30,
        help="Padding in pixels between pages for n-up output.",
    )

    # Soft mode options
    parser.add_argument(
        "--contrast",
        type=float,
        default=1.65,
        help="Soft mode contrast amount.",
    )

    parser.add_argument(
        "--black-point",
        type=int,
        default=85,
        help="Soft mode: pixels below this become black.",
    )

    parser.add_argument(
        "--white-point",
        type=int,
        default=225,
        help="Soft mode: pixels above this become white.",
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=1.10,
        help="Soft mode gamma. Higher darkens midtones slightly.",
    )

    # BW mode options
    parser.add_argument(
        "--threshold",
        type=int,
        default=175,
        help="BW mode threshold. Higher makes more pixels black.",
    )

    parser.add_argument(
        "--dither",
        action="store_true",
        help="BW mode: use dithering. Better image detail, but can make text noisy.",
    )

    # Adaptive options
    parser.add_argument(
        "--block-size",
        type=int,
        default=35,
        help="Adaptive mode block size. Must be odd. Larger = smoother.",
    )

    parser.add_argument(
        "--adaptive-c",
        type=int,
        default=11,
        help="Adaptive mode C value. Higher usually makes less black.",
    )

    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable slight smoothing. Use if text becomes too soft.",
    )

    parser.add_argument(
        "--image-format",
        choices=["jpeg", "png"],
        default="jpeg",
        help="Temporary image format. jpeg is smaller, png is lossless but huge.",
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality for output pages. 90-95 is usually good.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        convert_pdf(args)
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
