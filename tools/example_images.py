"""ZIP для знакомства с L13.1 без личных фотографий."""
import io
import random
import zipfile

from PIL import Image, ImageDraw


def example():
    rng = random.Random(42)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for shape, color in [("circle", (60,180,242)), ("square", (242,158,48)), ("triangle", (145,88,240))]:
            for i in range(256):
                canvas = Image.new("RGB", (96, 96), (18,23,44))
                draw = ImageDraw.Draw(canvas)
                x, y, r = rng.randint(40,56), rng.randint(40,56), rng.randint(23,37)
                fill = tuple(v+rng.randint(-12,12) for v in color)
                if shape == "triangle":
                    draw.polygon([(x,y-r), (x-r,y+r), (x+r,y+r)], fill)
                elif shape == "circle":
                    draw.ellipse((x-r,y-r,x+r,y+r), fill)
                else:
                    draw.rectangle((x-r,y-r,x+r,y+r), fill)
                image = io.BytesIO()
                canvas.resize((64,64), Image.Resampling.LANCZOS).save(image, "PNG")
                archive.writestr(f"{shape}/{i:03d}.png", image.getvalue())
    return buf.getvalue()
