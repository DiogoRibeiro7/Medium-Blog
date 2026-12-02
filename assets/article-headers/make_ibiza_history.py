"""Header for 'Ibiza from 1960 to 2025, Measured in Beds, Flights and Club Tickets': the sun sets
over the sea west of the island, between a headland with a whitewashed farmhouse and a steep islet.
Its reflection on the water is drawn as 26 strokes, one per year from 2000 (at the horizon) to 2025
(nearest the viewer), each as long as that year's passenger count at Ibiza airport, as printed by the
ibiza-history companion. The two pandemic years are the dim strokes near the bottom."""

import math

W, H = 1600, 900
HZ = 520  # horizon
SX, SR = 800, 158  # sun centre x and radius
# Ibiza airport passengers, 2000-2025 (Aena), from ibiza-history/output.txt.
PAX = [
    4475708, 4472279, 4094446, 4157291, 4171580, 4164703, 4460141, 4765625, 4647487, 4572819,
    5040800, 5643180, 5555048, 5726579, 6212198, 6477283, 7416368, 7903892, 8104316, 8155635,
    2110348, 4851941, 8156708, 8931598, 9069410, 9138224,
]  # fmt: skip
YEARS = list(range(2000, 2026))

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<defs>",
    '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#0d1630"/><stop offset="0.38" stop-color="#2c2a5c"/>'
    '<stop offset="0.72" stop-color="#9a4268"/><stop offset="0.92" stop-color="#e5764f"/>'
    '<stop offset="1" stop-color="#f6a95c"/></linearGradient>',
    '<linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#3a2b52"/><stop offset="0.35" stop-color="#1c1d3d"/>'
    '<stop offset="1" stop-color="#080c1c"/></linearGradient>',
    '<radialGradient id="sun" cx="50%" cy="60%" r="60%"><stop offset="0" stop-color="#fff1c4"/>'
    '<stop offset="0.55" stop-color="#ffc46b"/><stop offset="1" stop-color="#f47230"/></radialGradient>',
    '<radialGradient id="halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffb46a" stop-opacity="0.55"/>'
    '<stop offset="0.5" stop-color="#f47230" stop-opacity="0.16"/><stop offset="1" stop-color="#f47230" stop-opacity="0"/></radialGradient>',
    '<linearGradient id="stroke" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#f47230" stop-opacity="0.15"/>'
    '<stop offset="0.5" stop-color="#ffd08a"/><stop offset="1" stop-color="#f47230" stop-opacity="0.15"/></linearGradient>',
    f'<clipPath id="above"><rect x="0" y="0" width="{W}" height="{HZ}"/></clipPath>',
    "</defs>",
    f'<rect width="{W}" height="{HZ}" fill="url(#sky)"/>',
    f'<rect y="{HZ}" width="{W}" height="{H - HZ}" fill="url(#sea)"/>',
]

# A few stars high in the sky, placed on a fixed pseudo-random pattern.
for k in range(46):
    x = (k * 337 + 91) % W
    y = (k * 151 + 37) % 260
    r = 0.9 + (k % 3) * 0.5
    out.append(f'<circle cx="{x}" cy="{y}" r="{r:.1f}" fill="#f4efe6" opacity="{0.25 + (k % 4) * 0.15:.2f}"/>')

# The sun, half set, with a soft halo.
out.append(f'<g clip-path="url(#above)"><circle cx="{SX}" cy="{HZ}" r="{SR * 2.6:.0f}" fill="url(#halo)"/>')
out.append(f'<circle cx="{SX}" cy="{HZ + 18}" r="{SR}" fill="url(#sun)"/></g>')

# A steep islet to the right of the sun, and a smaller rock beside it.
islet = [(1060, HZ), (1102, HZ - 52), (1131, HZ - 96), (1158, HZ - 150), (1176, HZ - 171), (1192, HZ - 160),
         (1214, HZ - 118), (1246, HZ - 74), (1290, HZ - 30), (1330, HZ)]  # fmt: skip
out.append('<polygon points="' + " ".join(f"{x},{y}" for x, y in islet) + '" fill="#241a33"/>')
out.append(f'<polygon points="1345,{HZ} 1368,{HZ - 26} 1392,{HZ - 31} 1420,{HZ}" fill="#241a33"/>')

# A headland on the left with a whitewashed farmhouse: cubes, flat roofs, one dark door.
head = [(0, HZ - 92), (88, HZ - 104), (196, HZ - 98), (282, HZ - 76), (352, HZ - 40), (420, HZ - 12), (470, HZ), (0, HZ)]
out.append('<polygon points="' + " ".join(f"{x},{y}" for x, y in head) + '" fill="#1d1529"/>')
fx, fy = 120, HZ - 102
for dx, dy, w, h, shade in ((0, -38, 62, 38, "#efe3d6"), (58, -56, 50, 56, "#f7ece0"), (104, -30, 40, 30, "#e4d4c6")):
    out.append(f'<rect x="{fx + dx}" y="{fy + dy}" width="{w}" height="{h}" fill="{shade}"/>')
out.append(f'<rect x="{fx + 76}" y="{fy - 24}" width="13" height="24" fill="#3a2a3f"/>')
out.append(f'<rect x="{fx + 16}" y="{fy - 26}" width="11" height="10" fill="#3a2a3f"/>')
# Warm light on the west faces of the farmhouse.
out.append(f'<rect x="{fx + 58}" y="{fy - 56}" width="50" height="56" fill="#f6a95c" opacity="0.18"/>')

# Horizon line, then the reflection: one stroke per year, 2000 at the horizon, 2025 nearest the viewer.
out.append(f'<rect x="0" y="{HZ - 1}" width="{W}" height="2" fill="#ffcf8a" opacity="0.35"/>')
top, bottom = HZ + 16, H - 34
step = (bottom - top) / (len(PAX) - 1)
widest = 560
for i, (year, p) in enumerate(zip(YEARS, PAX, strict=True)):
    y = top + i * step
    thick = 3.0 + 6.5 * i / (len(PAX) - 1)  # thicker as the water comes nearer
    w = widest * p / max(PAX)
    dim = year in (2020, 2021)
    opacity = 0.32 if dim else 0.5 + 0.5 * i / (len(PAX) - 1)
    wobble = 6 * math.sin(i * 1.7)
    out.append(
        f'<rect x="{SX - w / 2 + wobble:.1f}" y="{y - thick / 2:.1f}" width="{w:.1f}" height="{thick:.1f}" rx="{thick / 2:.1f}" '
        f'fill="url(#stroke)" opacity="{opacity:.2f}"/>'
    )

# Two small year marks at the ends of the reflection.
label = 'font-family="Anonymous Pro" font-size="17" fill="#d8c7d9" opacity="0.75"'
out.append(f'<text x="{SX + widest / 2 + 34}" y="{top + 5}" {label}>2000</text>')
out.append(f'<text x="{SX + widest / 2 + 34}" y="{bottom + 6}" {label}>2025</text>')
out.append(
    f'<text x="{W - 40}" y="{H - 26}" text-anchor="end" font-family="DM Sans" font-size="15" letter-spacing="3" '
    f'fill="#a99bb8" opacity="0.8">IBIZA · PASSENGERS · 2000–2025</text>'
)

out.append("</svg>")
with open("ibiza-history.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
