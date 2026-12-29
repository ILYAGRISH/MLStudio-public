"""L13: local training run adapted from the Colab linked in the course."""
import io

from PIL import Image, ImageDraw, ImageFont


def frame(history, real, fake):
    image = Image.new("RGB", (1000, 560), "white")
    pen = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 20)
    blue, orange = "#2166a5", "#e2721b"
    for top, height in [(55, 140), (275, 250)]:
        for k in range(11):
            x = 50 + k * 90
            pen.line((x, top, x, top + height), "#e2e7ef")
        for k in range(6):
            y = top + height * k / 5
            pen.line((50, y, 950, y), "#e2e7ef")
    pen.text((50, 12), "Потери: дискриминатор", blue, font)
    pen.text((300, 12), "генератор", orange, font)
    pen.text((750, 12), f"Шаг {len(history)} / 10000", "#24314f", font)
    for i, color in enumerate((blue, orange)):
        pen.line([(50 + n * .09, 195 - min(1.5, h[i]) * 140 / 1.5)
                  for n, h in enumerate(history)], color, 2)
    pen.text((50, 226), "Данные: y = x²", blue, font)
    pen.text((236, 226), "точки генератора", orange, font)
    for pts, color in [(real, blue), (fake, orange)]:
        for x, y in pts:
            if -1.1 < x < 1.1 and -.1 < y < 1.1:
                pen.circle((500 + x * 405, 504 - y * 208), 2, color)
    return image


def train():
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)

    def network(inputs, outputs):
        return nn.Sequential(nn.Linear(inputs, 50), nn.ReLU(), nn.Linear(50, 50), nn.ReLU(),
                             nn.Linear(50, outputs))

    gen, disc = network(10, 2), network(2, 1)
    opt_g = torch.optim.Adam(gen.parameters(), lr=.0003)
    opt_d = torch.optim.Adam(disc.parameters(), lr=.0003)
    loss = nn.BCEWithLogitsLoss()
    yes, no = torch.ones(512, 1), torch.zeros(512, 1)
    history, frames = [], []
    for i in range(1, 10001):
        x = torch.rand(512, 1) * 2 - 1
        real = torch.cat((x, x.square()), dim=1)
        fake = gen(torch.randn(512, 10))
        opt_d.zero_grad()
        d = loss(disc(real), yes) + loss(disc(fake.detach()), no)
        d.backward()
        opt_d.step()
        opt_g.zero_grad()
        g = loss(disc(fake), yes)
        g.backward()
        opt_g.step()
        history.append((d.item() / 2, g.item()))
        if i % 100 == 0:
            frames.append(frame(history, real.tolist(), fake.detach().tolist()))
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], loop=0,
                   duration=[110] * 99 + [1400])
    return out.getvalue()
