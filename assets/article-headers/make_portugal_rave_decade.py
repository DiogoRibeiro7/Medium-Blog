"""Header for 'Portugal's Rave Decade, 1993-2001: Kaos Records, the Castle Raves and the Generation That
Filled Them': a castle on a hill at night, with a fan of light beams rising from its courtyard. There are
66 beams, one per year from 1960 (far left) to 2025 (far right), each as long as Portugal's population
aged 20-29 on 1 January of that year (Eurostat demo_pjangroup, as read by the portugal-rave-decade
companion). The nine warm beams are the rave decade, 1993-2001. The beams from 2022 are dashed because
Eurostat flags a break in series that year."""

import math

W, H = 1600, 900
OX, OY = 800, 646  # beam origin, hidden behind the castle wall
RMAX = 600  # length of the longest beam
A0, A1 = 163.0, 17.0  # angles of the first (1960) and last (2025) beams, degrees above the horizontal
# Population aged 20-29 on 1 January, Portugal, 1960-2025 (Eurostat demo_pjangroup, 20-24 plus 25-29).
POP = [
    1393220, 1378398, 1370630, 1355220, 1344450, 1325820, 1291100, 1247700, 1214580, 1197150,
    1160880, 1153727, 1181190, 1235760, 1285940, 1329460, 1322370, 1351650, 1382480, 1402700,
    1423330, 1446134, 1482400, 1516224, 1546797, 1577175, 1590132, 1593708, 1572132, 1552819,
    1528121, 1507506, 1512914, 1524546, 1536252, 1549755, 1566289, 1581110, 1590880, 1592089,
    1591276, 1596684, 1594764, 1583366, 1560202, 1523869, 1474720, 1421304, 1370152, 1325205,
    1286464, 1246646, 1213941, 1175755, 1143438, 1112696, 1097506, 1086915, 1084240, 1083556,
    1093639, 1102136, 1165826, 1249508, 1319574, 1350929,
]  # fmt: skip
YEARS = list(range(1960, 2026))
RAVE = range(1993, 2002)
BREAK = 2022
assert len(POP) == len(YEARS)

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<defs>",
    '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#05081a"/><stop offset="0.55" stop-color="#101a3d"/>'
    '<stop offset="0.85" stop-color="#1f2452"/><stop offset="1" stop-color="#2a2350"/></linearGradient>',
    '<radialGradient id="haze" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#f47230" stop-opacity="0.38"/>'
    '<stop offset="0.45" stop-color="#7a3d7a" stop-opacity="0.16"/><stop offset="1" stop-color="#101a3d" stop-opacity="0"/></radialGradient>',
    f'<linearGradient id="cool" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{RMAX}" y2="0">'
    '<stop offset="0" stop-color="#5fe0c8" stop-opacity="0.85"/>'
    '<stop offset="1" stop-color="#5fe0c8" stop-opacity="0.08"/></linearGradient>',
    f'<linearGradient id="warm" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{RMAX}" y2="0">'
    '<stop offset="0" stop-color="#ffd08a"/>'
    '<stop offset="0.5" stop-color="#f47230" stop-opacity="0.9"/><stop offset="1" stop-color="#f47230" stop-opacity="0.15"/></linearGradient>',
    '<filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="4"/></filter>',
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#sky)"/>',
]

# A few stars, on a fixed pseudo-random pattern, kept to the upper corners.
for k in range(60):
    x = (k * 409 + 53) % W
    y = (k * 173 + 29) % 330
    if abs(x - OX) < 520 and y > 120:
        continue
    r = 0.8 + (k % 3) * 0.5
    out.append(f'<circle cx="{x}" cy="{y}" r="{r:.1f}" fill="#f4efe6" opacity="{0.2 + (k % 4) * 0.14:.2f}"/>')

out.append(f'<ellipse cx="{OX}" cy="{OY}" rx="760" ry="430" fill="url(#haze)"/>')

# The beams. Each is drawn twice: a blurred wide stroke for the glow and a thin sharp one on top.
hi = max(POP)
ends = []
for i, (year, pop) in enumerate(zip(YEARS, POP, strict=True)):
    a = math.radians(A0 + (A1 - A0) * i / (len(YEARS) - 1))
    r = RMAX * pop / hi
    x, y = OX + r * math.cos(a), OY - r * math.sin(a)
    ends.append((x, y))
    warm = year in RAVE
    grad = "warm" if warm else "cool"
    dash = ' stroke-dasharray="14 9"' if year >= BREAK else ""
    # Rotate a horizontal gradient line into place so the colour fades along the beam.
    deg = -math.degrees(a)
    out.append(
        f'<g transform="translate({OX},{OY}) rotate({deg:.3f})">'
        f'<line x1="0" y1="0" x2="{r:.1f}" y2="0" stroke="url(#{grad})" stroke-width="{9 if warm else 6}" '
        f'opacity="{0.55 if warm else 0.3}" filter="url(#glow)"/>'
        f'<line x1="0" y1="0" x2="{r:.1f}" y2="0" stroke="url(#{grad})" stroke-width="{2.6 if warm else 1.6}"'
        f' stroke-linecap="round"{dash}/></g>'
    )

# The hill.
hill = "M0,900 L0,812 C220,770 420,716 600,704 C700,698 900,698 1000,704 C1180,716 1380,770 1600,808 L1600,900 Z"
out.append(f'<path d="{hill}" fill="#070a16"/>')


def merlons(x0: float, x1: float, top: float, size: float = 26, gap: float = 20) -> str:
    """A crenellated top edge from x0 to x1: merlons of the given size separated by gaps."""
    pts = [f"{x0},{top + size}"]
    x = x0
    while x + size <= x1 + 0.1:
        pts += [f"{x},{top}", f"{x + size},{top}", f"{x + size},{top + size}"]
        x += size + gap
        if x <= x1:
            pts.append(f"{x},{top + size}")
    pts.append(f"{x1},{top + size}")
    return " ".join(pts)


WALL = "#0c1022"
# Curtain wall between the two towers.
wall_top = 612
out.append(f'<rect x="430" y="{wall_top + 24}" width="740" height="{712 - wall_top - 24}" fill="{WALL}"/>')
out.append(f'<polygon points="{merlons(430, 1170, wall_top, 24, 18)} 1170,712 430,712" fill="{WALL}"/>')
# Two towers and a taller keep slightly right of centre.
for x0, x1, top in ((380, 500, 520), (1100, 1220, 528), (872, 982, 458)):
    out.append(f'<rect x="{x0}" y="{top + 26}" width="{x1 - x0}" height="{720 - top - 26}" fill="{WALL}"/>')
    out.append(f'<polygon points="{merlons(x0 - 8, x1 + 8, top, 26, 16)} {x1 + 8},{top + 40} {x0 - 8},{top + 40}" fill="{WALL}"/>')
# Arrow slits, a few lit from inside.
for k, (sx, sy) in enumerate(((430, 590), (452, 640), (1150, 600), (1170, 650), (915, 520), (940, 580), (927, 640))):
    lit = k in (1, 4, 6)
    out.append(f'<rect x="{sx}" y="{sy}" width="6" height="22" rx="3" fill="{"#ffb46a" if lit else "#1b2142"}" opacity="{0.9 if lit else 1}"/>')
# The gate, open and lit.
out.append('<path d="M772,712 L772,668 Q800,640 828,668 L828,712 Z" fill="#f47230" opacity="0.85"/>')
out.append('<path d="M780,712 L780,672 Q800,652 820,672 L820,712 Z" fill="#ffd08a" opacity="0.8"/>')

# Small labels at the tips of the first, the rave-decade and the last beams.
font = 'font-family="Anonymous Pro, monospace" font-size="19" fill="#f4efe6"'
x, y = ends[0]
out.append(f'<text x="{x - 10:.0f}" y="{y + 6:.0f}" text-anchor="end" {font} opacity="0.7">1960</text>')
x, y = ends[-1]
out.append(f'<text x="{x + 10:.0f}" y="{y + 6:.0f}" text-anchor="start" {font} opacity="0.7">2025</text>')
mid = YEARS.index(1997)
x, y = ends[mid]
out.append(f'<text x="{x:.0f}" y="{y - 16:.0f}" text-anchor="middle" {font} fill-opacity="1" opacity="0.85">1993–2001</text>')

out.append("</svg>")
with open("portugal-rave-decade.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
