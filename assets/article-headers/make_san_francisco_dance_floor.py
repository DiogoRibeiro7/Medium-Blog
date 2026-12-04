"""Header for 'From Hi-NRG to the Desert: AIDS, Raves and Two Tech Booms on San Francisco's Dance Floors, 1977-2019':
a temporary city on the playa seen at a low angle, drawn as concentric open rings around a small fire, the shape of
Black Rock City's plan, with the open side towards a full moon rising through fog. Each arc is one year of Burning Man
from 1986 (innermost) to 2025 (outermost), with a radius that grows with the square root of that year's population
as printed by the san-francisco-dance-floor companion, so the area inside each arc follows the size of the crowd.
The four blue arcs are the Baker Beach years in San Francisco (1986-1989), the gold arcs the desert. The dashed
arcs are 2020 and 2021, when there was no regular event."""

import math

W, H = 1600, 900
CX, CY = 800, 640
A0, A1 = -45.0, 225.0  # the rings run from the far right, round the near side, to the far left (open at the back)
TILT = 0.36  # vertical squash for the low viewing angle

# year: population (Wikipedia event table, as read by the companion)
POP = {1986: 35, 1987: 80, 1988: 200, 1989: 300, 1990: 120, 1991: 250, 1992: 600, 1993: 1000, 1994: 2000,
       1995: 4000, 1996: 8000, 1997: 10000, 1998: 15000, 1999: 23000, 2000: 25400, 2001: 25659, 2002: 28979,
       2003: 30586, 2004: 35664, 2005: 35567, 2006: 38989, 2007: 47097, 2008: 49599, 2009: 43558, 2010: 51525,
       2011: 53963, 2012: 56149, 2013: 69613, 2014: 65922, 2015: 67564, 2016: 67290, 2017: 69493, 2018: 70248,
       2019: 78850, 2020: 5000, 2021: 20000, 2022: 75069, 2023: 74126, 2024: 69141, 2025: 72181}  # fmt: skip


def radius(pop: int) -> float:
    return 24 + 1.36 * math.sqrt(pop)


def point(r: float, deg: float) -> tuple[float, float]:
    t = math.radians(deg)
    return CX + r * math.cos(t), CY + TILT * r * math.sin(t)


def arc(r: float) -> str:
    n = 120
    pts = [point(r, A0 + (A1 - A0) * i / n) for i in range(n + 1)]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<defs>",
    '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0a0d1c"/>'
    '<stop offset="0.65" stop-color="#151127"/><stop offset="1" stop-color="#2a1b1a"/></linearGradient>',
    '<radialGradient id="moon" cx="0.42" cy="0.4" r="0.65"><stop offset="0" stop-color="#fff8e8"/>'
    '<stop offset="0.7" stop-color="#f1e6cc"/><stop offset="1" stop-color="#d9cba9"/></radialGradient>',
    '<filter id="glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="14"/></filter>',
    '<filter id="haze" x="-20%" y="-200%" width="140%" height="500%"><feGaussianBlur stdDeviation="18"/></filter>',
    '<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3"/></filter>',
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#sky)"/>',
]

# A full moon in the opening of the arcs, with a wide halo.
MX, MY, MR = 800, 215, 74
out.append(f'<circle cx="{MX}" cy="{MY}" r="{MR * 2.4:.0f}" fill="#f6e7c4" opacity="0.10" filter="url(#glow)"/>')
out.append(f'<circle cx="{MX}" cy="{MY}" r="{MR * 1.35:.0f}" fill="#f6e7c4" opacity="0.18" filter="url(#glow)"/>')
out.append(f'<circle cx="{MX}" cy="{MY}" r="{MR}" fill="url(#moon)"/>')
for dx, dy, rr in ((-22, -14, 13), (18, 20, 9), (-6, 30, 6), (26, -24, 7)):
    out.append(f'<circle cx="{MX + dx}" cy="{MY + dy}" r="{rr}" fill="#d8c9a6" opacity="0.45"/>')

# Fog: long blurred bands drifting across the moon and the upper sky.
for y, x0, x1, op in ((160, 420, 1250, 0.20), (250, 560, 1400, 0.24), (318, 300, 1180, 0.14), (95, 0, 640, 0.10),
                      (120, 1000, 1600, 0.10)):  # fmt: skip
    out.append(f'<rect x="{x0}" y="{y - 14}" width="{x1 - x0}" height="28" rx="14" fill="#c9cfe6" opacity="{op}" filter="url(#haze)"/>')

# The playa: a faint warm floor under the city.
out.append(f'<rect x="0" y="{CY - 175}" width="{W}" height="{H - CY + 175}" fill="#3a2418" opacity="0.35" filter="url(#haze)"/>')

# The arcs, one per year, innermost first.
for year in sorted(POP):
    r = radius(POP[year])
    beach = year < 1990
    gap = year in (2020, 2021)
    colour = "#3a9bff" if beach else "#f2a600"
    width = 2.6 if beach else 1.9
    op = 0.95 if beach else (0.35 if gap else 0.78)
    dash = ' stroke-dasharray="4 10"' if gap else ""
    if not gap:
        out.append(f'<path d="{arc(r)}" fill="none" stroke="{colour}" stroke-width="{width * 3:.1f}" opacity="0.18" filter="url(#soft)"/>')
    out.append(f'<path d="{arc(r)}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" opacity="{op}"{dash}/>')

# The fire at the centre.
out.append(f'<ellipse cx="{CX}" cy="{CY}" rx="34" ry="20" fill="#f47230" opacity="0.6" filter="url(#glow)"/>')
out.append(f'<ellipse cx="{CX}" cy="{CY}" rx="6" ry="4" fill="#ffd9a8"/>')

# Two quiet labels, at the ends of the innermost and outermost arcs.
font = 'font-family="Anonymous Pro, monospace" font-size="17"'
out.append(f'<text x="{CX}" y="{CY - 52}" text-anchor="middle" {font} fill="#9cc9ff" opacity="0.9">1986-1989, Baker Beach</text>')
x, y = point(radius(POP[2019]), A0)
out.append(f'<text x="{x + 16:.0f}" y="{y - 8:.0f}" {font} fill="#f2c64d" opacity="0.85">2019, 78,850 people</text>')
out.append("</svg>")

with open("san-francisco-dance-floor.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
