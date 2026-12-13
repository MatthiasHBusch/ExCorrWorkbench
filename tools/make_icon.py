"""Draws the app icon (src/excorr_workbench/web/excorr.ico: browser tab, or a shortcut of one's own): an aromatic ring on a
teal tile. Run once after a change: .venv/Scripts/python tools/make_icon.py"""
import math
import pathlib

from PIL import Image, ImageDraw

OUT = pathlib.Path(__file__).resolve().parents[1] / "src" / "excorr_workbench" / "web" / "excorr.ico"
N = 1024                                    # drawn large, scaled down per icon size

img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([40, 40, N - 40, N - 40], radius=190, fill=(31, 111, 139, 255))
c, r = N / 2, N * 0.33
hexagon = [(c + r * math.cos(math.radians(90 + 60 * k)), c + r * math.sin(math.radians(90 + 60 * k))) for k in range(6)]
d.polygon(hexagon, outline=(255, 255, 255, 255), width=int(N * 0.07))
ri = r * 0.52
d.ellipse([c - ri, c - ri, c + ri, c + ri], outline=(255, 255, 255, 255), width=int(N * 0.055))
img.save(OUT, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(OUT)
