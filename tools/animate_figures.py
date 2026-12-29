"""Locally drawn teaching animations when the article only has still images."""
import io
import math
import random
from PIL import Image, ImageDraw, ImageFont

INK = "#222d44"
COLORS = ["#e6416e", "#ef9b2b", "#27a568", "#469bda"]
FONT = ImageFont.truetype("arial.ttf", 21)


def gif(frames, delay=90):
    output = io.BytesIO()
    frames[0].save(output, "GIF", save_all=True, append_images=frames[1:], loop=0,
                   duration=[delay] * (len(frames) - 1) + [max(900, delay)])
    return output.getvalue()


def characters(source):
    image = Image.open(io.BytesIO(source)).convert("RGB")
    frames = []
    for k, x in enumerate((303, 465, 623, 783)):
        frame = Image.new("RGB", (image.width, image.height + 98), "white")
        frame.paste(image, (0, 98))
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((x-54, 108, x+54, frame.height-8), 14, outline="#6146cd", width=6)
        draw.text((451, 45), f'Вход: «{"hello"[:k+1]}»    →    Целевой символ: «{"ello"[k]}»',
                  INK, ImageFont.truetype("arialbd.ttf", 33), anchor="mm")
        frames.append(frame)
    return gif(frames, 1400)


def sigma():
    rng = random.Random(42)
    noise = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(260)]
    frames = []
    for n in range(60):
        s = 1.05 * (.025 ** (n / 59))
        image = Image.new("RGB", (610, 590), "white")
        draw = ImageDraw.Draw(image)
        for k in range(-4, 5):
            x, y = 275 + 55*k, 320 - 55*k
            draw.line((x, 100, x, 540), "#d5dce8")
            draw.line((55, y, 495, y), "#d5dce8")
            draw.text((x, 561), str(k), INK, FONT, anchor="mm")
            draw.text((29, y), str(k), INK, FONT, anchor="mm")
        draw.text((345, 46), f"σ₁ = σ₂ = {s:.3f}", INK, FONT)
        for a, b in noise:
            x, y = 198 + 55*a*s, 342 - 55*b*s
            if 55 < x < 495 and 100 < y < 540:
                draw.circle((x, y), 4, "#18895c", "white")
        for center, vertical in [(198, False), (342, True)]:
            for d in range(-140, 141):
                h = 75 * math.exp(-.5 * (d / (55 * s)) ** 2)
                if h > .2:
                    draw.line((503, center+d, 503+h, center+d) if vertical
                              else (center+d, 92, center+d, 92-h), "#18895c")
        frames.append(image)
    return gif(frames)


def interpolate(values, t):
    # Lagrange polynomial on samples spaced one unit apart.
    return sum(v * math.prod((t-j)/(i-j) for j in range(len(values)) if j != i)
               for i, v in enumerate(values))


def linear_demo(t):
    image = Image.new("RGB", (1080, 278), "white")
    draw = ImageDraw.Draw(image)
    for k, label in enumerate(("Ближайший сосед", "Линейная", "Кубическая")):
        x = 45 + k * 360
        values = [.83, .51, .94, .25] if k == 2 else [.51, .94]
        spacing = 270 / (len(values)-1)
        draw.line((x-15, 206, x+285, 206), INK, 2)
        draw.text((x+135, 243), label, INK, FONT, anchor="mm")
        def point(u):
            value = values[round(u)] if k == 0 else interpolate(values, u)
            return x + spacing*u, 206 - 178*value
        draw.line([point(i/100) for i in range(100*(len(values)-1)+1)], "#9aaabd", 3)
        for i in range(len(values)):
            draw.circle(point(i), 10, COLORS[i + (k != 2)])
        px, py = point(t * (len(values)-1))
        draw.line((px, 206, px, py), INK, 2)
        draw.circle((px, py), 7, INK, "white")
    return image


def surface(t, cubic):
    image = Image.new("RGB", (800, 620 if cubic else 400), "white")
    pen = ImageDraw.Draw(image)
    heights = [[85, 190, 207, 91], [178, 152, 50, 115],
               [347, 275, 164, 93], [296, 155, 204, 171]] if cubic else [[125, 235], [193, 81]]
    m = len(heights) - 1
    u, v = t*m, (.5 + .4*math.sin(2*math.pi*t))*m
    for mode in ([2] if cubic else [0, 1]):
        def project(i, j, h):
            if cubic:
                return 43 + i*167 + j*69, 365 + j*68 - h
            return 42 + mode*400 + i*220 + j*91, 255 + j*81 - h
        values = []
        for j, row in enumerate(heights):
            value = interpolate(row, u) if mode else row[round(u)]
            values.append(value)
            pen.line((project(0,j,0), project(m,j,0)), "#9aaabd", 2)
            pen.line((project(j,0,0), project(j,m,0)), "#9aaabd", 2)
            if mode:
                pen.line([project(k*m/80, j, interpolate(row,k*m/80)) for k in range(81)], "#9aaabd", 2)
            for i, height in enumerate(row):
                pos = project(i,j,height)
                pen.line((project(i,j,0), pos), COLORS[j], 2)
                pen.circle(pos, 8, COLORS[j])
            if mode:
                pen.circle(project(u,j,value), 6, "white", INK, 2)
        if mode:
            pen.line([project(u, k*m/80, interpolate(values,k*m/80)) for k in range(81)], INK, 3)
        top = project(u, v, interpolate(values,v) if mode else values[round(v)])
        pen.line((project(u,v,0),top), INK, 2)
        pen.circle(top, 7, INK, "white")
        pen.text((400 if cubic else 200+400*mode, image.height-22),
                 ["Ближайший сосед", "Билинейная", "Бикубическая"][mode], INK, FONT, anchor="mm")
    return image


def interpolation(name):
    frames = []
    for n in range(64):
        t = n/63
        frames.append(linear_demo(t) if name == "interpolation_1d.gif" else surface(t, name == "bicubic.gif"))
    return gif(frames)
