"""Animation: first-period winners, one period later. One dot = 10 accounts of data/accounts.csv that traded in both periods.

The counts come from the data. The bell shape and the position of each dot are SIMULATED, and the figure says so. Run: python3 animation.py
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import norm

N, WIN, AGAIN, NEW = 356, 109, 38, 62          # 3,557 accounts; 1,089 won in period 1; 381 of them won again; 616 of the other 2,468 won in period 2
S, W = 2, 1080                                 # supersampling, final size
BG, INK, SOFT, GREY, BLUE = "#ffffff", "#1f2a37", "#5b6673", "#c3c9d0", "#2a6fb0"
CELL, R, BASE, STEP = 25, 9.0, 850, 18.4       # bin width, dot radius, baseline y, vertical step (px)
Z, Z2 = norm.ppf(1 - WIN / N), norm.ppf(1 - (AGAIN + NEW) / N); SIG = 158                 # px per standard deviation
X0 = round(W / 2 + Z * SIG)                      # break-even line, right of the centre because of the fees


def sample():
    """Two years for each dot, with exactly the counts above."""
    rho = .12
    rng = np.random.default_rng(3)
    while True:
        a = rng.permutation(norm.ppf((np.arange(N) + .5) / N)); b = rho * a + (1 - rho**2)**.5 * rng.normal(size=N); b = norm.ppf((b.argsort().argsort() + .5) / N)
        w1, w2 = a > Z, b > Z2
        if w1.sum() == WIN and w2.sum() == AGAIN + NEW and (w1 & w2).sum() == AGAIN: return a, b + Z - Z2, w1, rho


def place(v, first):
    """Stack the dots in bins aligned with the break-even line; `first` dots go to the bottom of each stack."""
    k = np.floor((v - Z) * SIG / CELL).astype(int); y = np.zeros(N)
    for b in np.unique(k):
        i = np.flatnonzero(k == b); i = i[np.argsort(~first[i], kind="stable")]; y[i] = np.arange(len(i))
    return np.stack([X0 + (k + .5) * CELL, BASE - R - 3 - y * STEP], 1)


def font(size, bold=False): return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size * S, index=1 if bold else 0)
F_T, F_S, F_L, F_N = font(50, True), font(33), font(25), font(21)
def mix(c1, c2, t): p = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]); return tuple((p(c1) + (p(c2) - p(c1)) * t).round().astype(int))
def ease(t): return t * t * (3 - 2 * t)


def frame(pos, blue, title, sub, year, win):
    im = Image.new("RGB", (W * S, W * S), BG); d = ImageDraw.Draw(im)
    for k, l in enumerate(title.split("\n")): d.text((60 * S, (54 + 60 * k) * S), l, fill=INK, font=F_T)
    d.text((60 * S, 186 * S), sub, fill=SOFT, font=F_S); d.text((60 * S, 262 * S), year, fill=INK, font=F_S)
    d.line([(60 * S, BASE * S), ((W - 30) * S, BASE * S)], fill="#d8d8d8", width=2 * S); d.line([(X0 * S, 330 * S), (X0 * S, (BASE + 12) * S)], fill=INK, width=2 * S)
    c = mix(GREY, BLUE, blue)
    for (x, y), w in zip(pos, win): d.ellipse([(x - R) * S, (y - R) * S, (x + R) * S, (y + R) * S], fill=c if w else GREY)
    d.text(((X0 - 16) * S, (BASE + 20) * S), "lost money", fill=SOFT, font=F_L, anchor="ra"); d.text(((X0 + 16) * S, (BASE + 20) * S), "made money after fees", fill=SOFT, font=F_L)
    d.text((60 * S, 938 * S), "1 dot = 10 accounts that day traded in both periods, out of 10,000 drawn at random.", fill=SOFT, font=F_N)
    d.text((60 * S, 966 * S), "The counts are real. The bell shape and the place of each dot are simulated.", fill=SOFT, font=F_N)
    d.text((60 * S, 1000 * S), "Data: Hydromancer Reservoir (CC BY 4.0), Hyperliquid perpetuals. After Barber et al. (2014).", fill=SOFT, font=F_N)
    return im.resize((W, W), Image.LANCZOS)


def main():
    a, b, win, rho = sample(); A, B = place(a, win), place(b, win)
    print(f"dots {N}; winners year 1: {(a > Z).sum()}; year 2: {(b > Z).sum()}; both: {(win & (b > Z)).sum()}; correlation used {rho:.2f}; x from {min(A[:, 0].min(), B[:, 0].min()):.0f} to {max(A[:, 0].max(), B[:, 0].max()):.0f}; top y {min(A[:, 1].min(), B[:, 1].min()):.0f}")
    P1, P2 = "Nov 2025 to Apr 2026", "Apr to Sep 2026"; t1 = ("3,557 crypto day traders,\nfollowed for two periods", "Hyperliquid, accounts drawn at random", P1); t2 = ("31% of them\nmade money after fees", "The blue dots", P1)
    t3 = ("The same accounts,\nfive months later", "Where did the winners go?", P2); t4 = ("35% of the winners\nwon again", "38 of the 109 blue dots", P2); t5 = ("Among the losers,\n25% won this time", "A good period helps a little. It is weak evidence.", P2)
    fr, ms = [], []
    def add(im, t): fr.append(im); ms.append(t)
    add(frame(A, 0, *t1, win), 2200)
    for k in range(1, 7): add(frame(A, k / 6, *t2, win), 60)
    ms[-1] = 2800
    delay = np.random.default_rng(1).random(N) * .45; n = 32
    for k in range(1, n + 1):
        t = np.clip((k / n * 1.45 - delay), 0, 1); e = ease(t)[:, None]; P = A + (B - A) * e; P[:, 1] -= 60 * np.sin(np.pi * t) * (np.abs(B - A).sum(1) > 1); add(frame(P, 1, *t3, win), 60)
    ms[-1] = 1200
    add(frame(B, 1, *t4, win), 3400); add(frame(B, 1, *t5, win), 4200)
    pal = fr[7].quantize(64, dither=Image.Dither.NONE); q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in fr]
    q[0].save("figures/animation.gif", save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=False, disposal=1)
    return fr


if __name__ == "__main__": main()
