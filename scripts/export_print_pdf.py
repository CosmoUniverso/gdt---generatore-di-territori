"""Esporta le schede JPEG fronte/retro su pagine da 145 x 95 mm."""
import argparse
import json
from pathlib import Path
from PIL import Image

WIDTH = 145 / 25.4 * 72
HEIGHT = 95 / 25.4 * 72

def make_pdf(directory: Path, output: Path) -> int:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    count = int(manifest["count"])
    if count < 1 or manifest.get("errors"):
        raise ValueError("Manifesto con schede mancanti o errori")
    images = [directory / f"territorio_{n:03d}_{side}.jpg"
              for n in range(1, count + 1) for side in ("front", "back")]
    for image in images:
        with Image.open(image) as preview:
            if preview.format != "JPEG" or preview.mode != "RGB":
                raise ValueError(f"JPEG RGB richiesto: {image.name}")
            preview.verify()
    offsets = [0]
    with output.open("wb") as stream:
        stream.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        def obj(number, content):
            while len(offsets) <= number:
                offsets.append(0)
            offsets[number] = stream.tell()
            stream.write(f"{number} 0 obj\n".encode())
            stream.write(content.encode() if isinstance(content, str) else content)
            stream.write(b"\nendobj\n")
        obj(1, "<< /Type /Catalog /Pages 2 0 R >>")
        pages = [3 + 3*i for i in range(len(images))]
        children = " ".join(f"{n} 0 R" for n in pages)
        obj(2, f"<< /Type /Pages /Kids [{children}] /Count {len(pages)} >>")
        for page, image in zip(pages, images):
            with Image.open(image) as preview:
                w, h = preview.size
            scale = min((WIDTH-9)/w, (HEIGHT-9)/h)
            dw, dh = w*scale, h*scale
            x, y = (WIDTH-dw)/2, (HEIGHT-dh)/2
            content = f"q\n{dw:.4f} 0 0 {dh:.4f} {x:.4f} {y:.4f} cm\n/Im0 Do\nQ\n".encode()
            obj(page, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH:.4f} {HEIGHT:.4f}] /Resources << /XObject << /Im0 {page+2} 0 R >> >> /Contents {page+1} 0 R >>")
            obj(page+1, f"<< /Length {len(content)} >>\nstream\n".encode()+content+b"endstream")
            data = image.read_bytes()
            obj(page+2, f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(data)} >>\nstream\n".encode()+data+b"\nendstream")
        xref = stream.tell()
        stream.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            stream.write(f"{offset:010d} 00000 n \n".encode())
        stream.write(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return len(images)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Pagine esportate {make_pdf(args.cards, args.output)}")

if __name__ == "__main__":
    main()
