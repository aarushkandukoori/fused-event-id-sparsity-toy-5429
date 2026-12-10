"""Toy illustration on synthetic data (not a reproduction of any paper).

Inspired by Pang et al., SAGA: Structure-Attended Generative Action Embedding
Model that encodes Multi-Surface User Action Sequences (arXiv:2608.15429).

Question this toy asks: when every field of an action event is fused into one
opaque event ID, how does the number of fused fields K change how well a simple
count model can pick up a cross-field signal? In the generator, the product of
the next event depends only on the surface of the current event. Extra fields
(device, hour, channel, region) carry no signal but multiply the number of
distinct fused IDs.

All sizes, cardinalities and probabilities below are the toy's own choices.
Count models stand in for a learner. Nothing here is a transformer and nothing
here measures any published model.

Runs on the Python 3 standard library alone. If matplotlib is installed it is
used for the figure; otherwise a small built-in PNG writer draws it. The
numbers in results.json do not depend on which renderer is used.
"""
import bisect
import itertools
import json
import math
import random
import struct
import zlib
from pathlib import Path

FIELDS = ["product", "interaction", "surface", "device", "hour", "channel", "region"]
CARD = [12, 4, 5, 4, 4, 4, 4]  # values per field (toy choice)
SEQ_LEN = 20            # events per user
TRAIN_USERS = (250, 2500)  # small and large training sets
TEST_USERS = 1000
TEST_SEED = 0
SIGNAL = 0.7            # mass the current surface puts on its 3 preferred products
STAY = 0.6              # chance that surface or interaction repeats
BETA = 2.0              # smoothing strength toward the unigram
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


# ----------------------------------------------------------------- generator

def product_table():
    """P(next product | current surface). Each surface favors 3 products."""
    n_s, n_p = CARD[2], CARD[0]
    table = [[(1.0 - SIGNAL) / n_p] * n_p for _ in range(n_s)]
    for s in range(n_s):
        for j in range(3):
            table[s][(3 * s + j) % n_p] += SIGNAL / 3
    return table


def sticky(n):
    """Markov matrix that keeps the current value with extra probability STAY."""
    return [[(1.0 - STAY) / n + (STAY if i == j else 0.0) for j in range(n)]
            for i in range(n)]


def cumulative(table):
    """Row-wise cumulative sums, used for inverse-CDF sampling."""
    return [list(itertools.accumulate(row)) for row in table]


def draw(cdf, rng):
    """Sample one category from a cumulative distribution."""
    return min(bisect.bisect_left(cdf, rng.random()), len(cdf) - 1)


def simulate(n_users, seed):
    """Return a list of users; each user is a list of SEQ_LEN event tuples."""
    rng = random.Random(seed)
    pc = cumulative(product_table())
    ic = cumulative(sticky(CARD[1]))
    sc = cumulative(sticky(CARD[2]))
    noise = CARD[3:]
    users = []
    for _ in range(n_users):
        ev = tuple(int(rng.random() * c) for c in CARD)
        seq = [ev]
        for _ in range(SEQ_LEN - 1):
            nxt = (draw(pc[ev[2]], rng),   # cross-field: surface drives product
                   draw(ic[ev[1]], rng),   # same-field: interaction
                   draw(sc[ev[2]], rng))   # same-field: surface
            nxt += tuple(int(rng.random() * c) for c in noise)  # noise fields
            seq.append(nxt)
            ev = nxt
        users.append(seq)
    return users


def pairs(users):
    """Current event fields and next product for every adjacent pair of events."""
    xs = [seq[t] for seq in users for t in range(SEQ_LEN - 1)]
    ys = [seq[t + 1][0] for seq in users for t in range(SEQ_LEN - 1)]
    return xs, ys


def fused_id(xs, k):
    """One opaque ID per combination of the first k fields."""
    return [ev[:k] for ev in xs]


# ----------------------------------------------------------------- model

def cond_nll(c_tr, y_tr, c_te, y_te, n_y):
    """Held-out NLL of a smoothed count model p(y | context ID).

    p(y|c) = (n(c,y) + BETA * u(y)) / (n(c) + BETA), where u is the add-one
    unigram. An unseen context falls back to the unigram.
    Returns (mean NLL in nats, share of test contexts unseen in training).
    """
    uni_counts = [0] * n_y
    for y in y_tr:
        uni_counts[y] += 1
    uni = [(c + 1.0) / (len(y_tr) + n_y) for c in uni_counts]
    counts = {}
    for c, y in zip(c_tr, y_tr):
        row = counts.get(c)
        if row is None:
            row = counts[c] = [0] * n_y
        row[y] += 1
    totals = {c: sum(row) for c, row in counts.items()}
    logs, unseen = [], 0
    for c, y in zip(c_te, y_te):
        row = counts.get(c)
        if row is None:
            unseen += 1
            n_c, n_cy = 0, 0
        else:
            n_c, n_cy = totals[c], row[y]
        logs.append(math.log((n_cy + BETA * uni[y]) / (n_c + BETA)))
    return -math.fsum(logs) / len(logs), unseen / len(c_te)


# ----------------------------------------------------------------- matplotlib figure

def plot_mpl(ks, curves, unseen, refs, gains, path):
    """Two panels: NLL vs number of fused fields, and per-field NLL drop."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    small, large = TRAIN_USERS
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)
    a1.plot(ks, curves[small], "o-", color="black", label=f"fused ID, {small} train users")
    a1.plot(ks, curves[large], "s--", color="0.45", label=f"fused ID, {large} train users")
    a1.axhline(refs["surface"], color="black", ls="-.", lw=1,
               label=f"surface field only, {small} users")
    a1.axhline(refs["unigram"], color="0.5", ls=":", lw=1.5, label="no context (unigram)")
    a1.axhline(refs["floor"], color="black", ls=":", lw=1, label="true generator (floor)")
    for k, nll, u in zip(ks, curves[small], unseen[small]):
        a1.annotate(f"{100 * u:.0f}%", (k, nll), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7)
    top = max(max(curves[small]), refs["unigram"])
    a1.set_ylim(refs["floor"] - 0.1, top + 0.45)
    a1.set_xlabel("fields fused into one event ID (K)")
    a1.set_ylabel("held-out NLL of next product (nats)")
    a1.set_title("Labels: % of test IDs unseen (small set)", fontsize=9)
    a1.legend(fontsize=7, loc="upper right")
    best = max(range(len(gains)), key=lambda i: gains[i])
    shades = ["0.3" if i == best else "0.85" for i in range(len(gains))]
    a2.bar(range(len(FIELDS)), gains, color=shades, edgecolor="black")
    a2.axhline(0.0, color="black", lw=0.8)
    a2.set_xticks(range(len(FIELDS)))
    a2.set_xticklabels(FIELDS, rotation=45, ha="right", fontsize=8)
    a2.set_xlabel("single field of current event used as context")
    a2.set_ylabel("NLL drop vs no context (nats)")
    a2.set_title(f"Which field carries the signal ({small} users)", fontsize=9)
    fig.suptitle("Synthetic data (toy): next-product prediction from event fields", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- stdlib PNG fallback

def _glyph(h):
    return tuple(int(h[i:i + 2], 16) for i in range(0, 14, 2))


FONT = {ch: _glyph(h) for ch, h in {
    "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E",
    "D": "1C12111111121C", "E": "1F10101E10101F", "F": "1F10101E101010",
    "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E",
    "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E",
    "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E",
    "V": "11111111110A04", "W": "1111111515150A", "X": "11110A040A1111",
    "Y": "11110A04040404", "Z": "1F01020408101F",
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", " ": "00000000000000", ".": "00000000000C0C",
    ",": "000000000C0408", "%": "18190204081303", "(": "02040808080402",
    ")": "08040202020408", ":": "000C0C000C0C00", "-": "0000001F000000",
    "=": "00001F001F0000", "+": "0004041F040400", "/": "00010204081000",
    "_": "0000000000001F",
}.items()}

BLACK, MID, LIGHT, DARK = (0, 0, 0), (115, 115, 115), (217, 217, 217), (77, 77, 77)


class Canvas:
    """Minimal RGB raster with lines, boxes, disks and a 5x7 bitmap font."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pix = bytearray(b"\xff" * (w * h * 3))

    def rect(self, x0, y0, x1, y1, col):
        """Filled rectangle, inclusive pixel bounds."""
        x0, x1 = sorted((int(round(x0)), int(round(x1))))
        y0, y1 = sorted((int(round(y0)), int(round(y1))))
        xs, xe = max(0, x0), min(self.w - 1, x1)
        if xs > xe:
            return
        span = bytes(col) * (xe - xs + 1)
        for y in range(max(0, y0), min(self.h - 1, y1) + 1):
            i = (y * self.w + xs) * 3
            self.pix[i:i + len(span)] = span

    def box(self, x0, y0, x1, y1, col, width=2):
        for a, b, c, d in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
            self.line(a, b, c, d, col, width)

    def line(self, x0, y0, x1, y1, col, width=2, dash=None):
        """Thick line; dash is a list of on/off pixel lengths."""
        n = max(1, int(max(abs(x1 - x0), abs(y1 - y0))))
        length = math.hypot(x1 - x0, y1 - y0)
        period = sum(dash) if dash else 0
        h = width // 2
        for i in range(n + 1):
            t = i / n
            if dash:
                pos, acc, on = (t * length) % period, 0, True
                for j, seg in enumerate(dash):
                    acc += seg
                    if pos < acc:
                        on = j % 2 == 0
                        break
                if not on:
                    continue
            x = int(round(x0 + t * (x1 - x0)))
            y = int(round(y0 + t * (y1 - y0)))
            self.rect(x - h, y - h, x - h + width - 1, y - h + width - 1, col)

    def disk(self, cx, cy, r, col):
        cx, cy = int(round(cx)), int(round(cy))
        for dy in range(-r, r + 1):
            dx = int(math.sqrt(r * r - dy * dy))
            self.rect(cx - dx, cy + dy, cx + dx, cy + dy, col)

    def text(self, x, y, s, col=BLACK, scale=2, vertical=False, anchor="left"):
        """Upper-case bitmap text. vertical=True reads bottom to top."""
        s = s.upper()
        adv = 6 * scale
        width = len(s) * adv - scale
        off = {"left": 0, "center": -width // 2, "right": -width}[anchor]
        x, y = int(round(x)), int(round(y))
        for n, ch in enumerate(s):
            for r, bits in enumerate(FONT.get(ch, FONT[" "])):
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        u, v = off + n * adv + c * scale, r * scale
                        if vertical:
                            px, py = x + v, y - u - scale + 1
                        else:
                            px, py = x + u, y + v
                        self.rect(px, py, px + scale - 1, py + scale - 1, col)

    def save_png(self, path):
        stride = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.pix[y * stride:(y + 1) * stride])
                       for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        Path(path).write_bytes(png)


def nice_ticks(lo, hi):
    span = hi - lo
    step = 2.0
    for cand in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
        if span / cand <= 8:
            step = cand
            break
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 6) + 0.0)
        t += step
    return out


def frame(cv, box, lo, hi):
    """Draw axes box with y ticks; return a value-to-pixel map clamped to the box."""
    x0, y0, x1, y1 = box

    def ymap(v):
        return max(y0, min(y1, y1 - (v - lo) / (hi - lo) * (y1 - y0)))

    for t in nice_ticks(lo, hi):
        y = ymap(t)
        cv.line(x0 - 6, y, x0, y, BLACK, 2)
        cv.text(x0 - 10, y - 7, f"{t + 0.0:.2f}", anchor="right")
    cv.box(x0, y0, x1, y1, BLACK)
    return ymap


def plot_png(ks, curves, unseen, refs, gains, path):
    """Same two panels as plot_mpl, drawn with the standard library only."""
    small, large = TRAIN_USERS
    W, H = 1400, 740
    cv = Canvas(W, H)
    cv.text(W // 2, 14, "Synthetic data (toy): next-product prediction from event fields",
            anchor="center")

    # Left panel: NLL vs K.
    L = (110, 80, 660, 520)
    top = max(max(curves[small]), refs["unigram"])
    lo, hi = refs["floor"] - 0.1, top + 0.45
    ymap = frame(cv, L, lo, hi)

    def xmap(k):
        return L[0] + 30 + (k - 1) * (L[2] - L[0] - 60) / (len(ks) - 1)

    styles = [
        (refs["surface"], BLACK, 2, [12, 5, 3, 5]),
        (refs["unigram"], MID, 3, [3, 5]),
        (refs["floor"], BLACK, 2, [2, 4]),
    ]
    for v, col, wdt, dash in styles:
        cv.line(L[0] + 2, ymap(v), L[2] - 2, ymap(v), col, wdt, dash)
    pts_l = [(xmap(k), ymap(v)) for k, v in zip(ks, curves[large])]
    pts_s = [(xmap(k), ymap(v)) for k, v in zip(ks, curves[small])]
    for (xa, ya), (xb, yb) in zip(pts_l, pts_l[1:]):
        cv.line(xa, ya, xb, yb, MID, 3, [10, 6])
    for x, y in pts_l:
        cv.rect(x - 5, y - 5, x + 5, y + 5, MID)
    for (xa, ya), (xb, yb) in zip(pts_s, pts_s[1:]):
        cv.line(xa, ya, xb, yb, BLACK, 3)
    for (x, y), u in zip(pts_s, unseen[small]):
        cv.disk(x, y, 6, BLACK)
        cv.text(x, y - 26, f"{100 * u:.0f}%", anchor="center")
    for k in ks:
        x = xmap(k)
        cv.line(x, L[3], x, L[3] + 6, BLACK, 2)
        cv.text(x, L[3] + 10, str(k), anchor="center")
    cv.text((L[0] + L[2]) / 2, L[3] + 34, "fields fused into one event ID (K)", anchor="center")
    cv.text(22, (L[1] + L[3]) / 2, "held-out NLL of next product (nats)",
            vertical=True, anchor="center")
    cv.text((L[0] + L[2]) / 2, L[1] - 24, "Labels: % of test IDs unseen (small set)",
            anchor="center")

    legend = [
        (BLACK, 3, None, "disk", f"fused ID, {small} train users"),
        (MID, 3, [10, 6], "square", f"fused ID, {large} train users"),
        (BLACK, 2, [12, 5, 3, 5], None, f"surface field only, {small} users"),
        (MID, 3, [3, 5], None, "no context (unigram)"),
        (BLACK, 2, [2, 4], None, "true generator (floor)"),
    ]
    for i, (col, wdt, dash, marker, label) in enumerate(legend):
        y = 592 + 24 * i
        cv.line(L[0] + 10, y + 7, L[0] + 70, y + 7, col, wdt, dash)
        if marker == "disk":
            cv.disk(L[0] + 40, y + 7, 5, col)
        elif marker == "square":
            cv.rect(L[0] + 35, y + 2, L[0] + 45, y + 12, col)
        cv.text(L[0] + 82, y, label)

    # Right panel: per-field NLL drop.
    R = (820, 80, 1360, 520)
    g_lo, g_hi = min(0.0, min(gains)), max(0.0, max(gains))
    span = max(g_hi - g_lo, 0.05)
    lo, hi = g_lo - (0.05 * span if g_lo < 0 else 0.0), g_hi + 0.1 * span
    ymap = frame(cv, R, lo, hi)
    best = max(range(len(gains)), key=lambda i: gains[i])
    slot = (R[2] - R[0]) / len(FIELDS)
    for i, (name, g) in enumerate(zip(FIELDS, gains)):
        cx = R[0] + (i + 0.5) * slot
        bx0, bx1 = cx - 0.3 * slot, cx + 0.3 * slot
        ya, yb = ymap(max(g, 0.0)), ymap(min(g, 0.0))
        cv.rect(bx0, ya, bx1, yb, DARK if i == best else LIGHT)
        cv.box(bx0, ya, bx1, yb, BLACK, 2)
        cv.line(cx, R[3], cx, R[3] + 6, BLACK, 2)
        cv.text(cx - 7, R[3] + 10, name, vertical=True, anchor="right")
    if lo < 0.0:
        cv.line(R[0], ymap(0.0), R[2], ymap(0.0), BLACK, 2)
    cv.text((R[0] + R[2]) / 2, R[3] + 150, "single field of current event used as context",
            anchor="center")
    cv.text(720, (R[1] + R[3]) / 2, "NLL drop vs no context (nats)",
            vertical=True, anchor="center")
    cv.text((R[0] + R[2]) / 2, R[1] - 24, f"Which field carries the signal ({small} users)",
            anchor="center")
    cv.save_png(path)


def plot(ks, curves, unseen, refs, gains, path):
    """Use matplotlib if available, otherwise the built-in PNG writer."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        plot_png(ks, curves, unseen, refs, gains, path)
        return "built-in PNG writer (matplotlib not installed)"
    plot_mpl(ks, curves, unseen, refs, gains, path)
    return "matplotlib"


# ----------------------------------------------------------------- main

def main():
    """Run the sweep, print a summary, write results.json and figure.png."""
    OUT.mkdir(parents=True, exist_ok=True)
    n_p = CARD[0]
    x_te, y_te = pairs(simulate(TEST_USERS, TEST_SEED))
    ptab = product_table()
    floor = -math.fsum(math.log(ptab[x[2]][y]) for x, y in zip(x_te, y_te)) / len(y_te)
    ks = list(range(1, len(CARD) + 1))
    curves, unseen, data = {}, {}, {}
    for n_users in TRAIN_USERS:
        x_tr, y_tr = pairs(simulate(n_users, n_users))
        data[n_users] = (x_tr, y_tr)
        res = [cond_nll(fused_id(x_tr, k), y_tr, fused_id(x_te, k), y_te, n_p) for k in ks]
        curves[n_users] = [r[0] for r in res]
        unseen[n_users] = [r[1] for r in res]

    small, large = TRAIN_USERS
    x_tr, y_tr = data[small]
    unigram = cond_nll([0] * len(y_tr), y_tr, [0] * len(y_te), y_te, n_p)[0]
    field_nll = [cond_nll([e[j] for e in x_tr], y_tr, [e[j] for e in x_te], y_te, n_p)[0]
                 for j in range(len(CARD))]
    gains = [unigram - v for v in field_nll]
    best = max(range(len(gains)), key=lambda i: gains[i])
    refs = {"floor": floor, "unigram": unigram, "surface": field_nll[2]}
    renderer = plot(ks, curves, unseen, refs, gains, OUT / "figure.png")

    results = {
        "train_pairs_small": len(y_tr),
        "train_pairs_large": len(data[large][1]),
        "nll_floor": round(floor, 4),
        "nll_unigram": round(unigram, 4),
        "nll_fused_k3_small": round(curves[small][2], 4),
        "nll_fused_k7_small": round(curves[small][6], 4),
        "nll_fused_k7_large": round(curves[large][6], 4),
        "unseen_k7_small": round(unseen[small][6], 4),
        "unseen_k7_large": round(unseen[large][6], 4),
        "nll_surface_small": round(field_nll[2], 4),
        "top_field": FIELDS[best],
        "top_field_gain": round(gains[best], 4),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    print("Toy illustration on synthetic data. Held-out NLL of next product (nats).")
    print(f"  true generator floor: {floor:.3f}   no context: {unigram:.3f}")
    for n_users in TRAIN_USERS:
        row = "  ".join(f"K={k}:{v:.3f}({100 * u:.0f}%)"
                        for k, v, u in zip(ks, curves[n_users], unseen[n_users]))
        print(f"  fused ID, {n_users} train users [NLL(unseen share)]: {row}")
    print("  single-field NLL drop vs no context (small set):")
    for name, g in zip(FIELDS, gains):
        print(f"    {name:<12s} {g:+.4f}")
    print(f"Figure drawn with: {renderer}")
    print(f"Wrote {OUT / 'results.json'} and {OUT / 'figure.png'}")


if __name__ == "__main__":
    main()
