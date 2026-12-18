"""Generate multi-resolution PNG and Windows ICO application icons for Decode Vision."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]


def render_decode_vision_icon(size: int = 512) -> Image.Image:
    """Render crisp Decode Vision optical viewfinder + handwriting wave icon at high DPI."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Rounded dark navy plate
    pad = int(s * 0.04)
    rad = int(s * 0.22)
    d.rounded_rectangle([pad, pad, s - pad, s - pad], radius=rad, fill=(6, 9, 17, 255), outline=(30, 41, 59, 255), width=max(2, int(s * 0.025)))

    stroke = max(3, int(s * 0.055))
    c_cyan = (34, 211, 238, 255)
    c_blue = (59, 130, 246, 255)
    c_violet = (139, 92, 246, 255)

    m = int(s * 0.21)
    arm = int(s * 0.14)

    # Four viewfinder brackets
    d.line([(m, m + arm), (m, m), (m + arm, m)], fill=c_cyan, width=stroke, joint="curve")
    d.line([(s - m - arm, m), (s - m, m), (s - m, m + arm)], fill=c_cyan, width=stroke, joint="curve")
    d.line([(m, s - m - arm), (m, s - m), (m + arm, s - m)], fill=c_blue, width=stroke, joint="curve")
    d.line([(s - m - arm, s - m), (s - m, s - m), (s - m, s - m - arm)], fill=c_violet, width=stroke, joint="curve")

    # Handwriting pulse curve + DNA nodes
    pts = [
        (int(s * 0.27), int(s * 0.58)),
        (int(s * 0.36), int(s * 0.39)),
        (int(s * 0.46), int(s * 0.55)),
        (int(s * 0.56), int(s * 0.38)),
        (int(s * 0.65), int(s * 0.51)),
        (int(s * 0.74), int(s * 0.45)),
    ]
    d.line(pts, fill=c_cyan, width=stroke, joint="curve")

    r_node = int(s * 0.045)
    for cx, cy, col in [
        (pts[2][0], pts[2][1], c_blue),
        (pts[3][0], pts[3][1], c_violet),
    ]:
        d.ellipse([cx - r_node, cy - r_node, cx + r_node, cy + r_node], fill=col)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    targets_png = [
        REPO_ROOT / "desktop" / "resources" / "icon.png",
        REPO_ROOT / "installer" / "assets" / "decode_vision_512.png",
    ]
    targets_ico = [
        REPO_ROOT / "desktop" / "resources" / "icon.ico",
        REPO_ROOT / "installer" / "assets" / "decode_vision.ico",
    ]

    master = render_decode_vision_icon(512)
    for p in targets_png:
        p.parent.mkdir(parents=True, exist_ok=True)
        master.save(p, format="PNG")
        print(f"Saved PNG icon: {p}")

    for p in targets_ico:
        p.parent.mkdir(parents=True, exist_ok=True)
        master.save(
            p,
            format="ICO",
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )
        print(f"Saved ICO icon: {p}")


if __name__ == "__main__":
    main()
