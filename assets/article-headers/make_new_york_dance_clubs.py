"""Header for 'Licences, Leases and Parties: New York's Dance Clubs from the Paradise Garage to Twilo, 1987-2001':
a night map of Manhattan's West Side street grid, laid on its side (streets run left to right from below Houston
Street to 50th Street, avenues stack from the Hudson at the top to Third Avenue at the bottom), with a glowing
point for each venue in the new-york-dance-clubs companion. The area of each point grows with the years the venue
was open, orange for megaclubs and blue for DJ clubs. The gold dotted path joins the addresses that Shelter moved
between, the party that outlasted its rooms. Positions are approximate block positions from the addresses."""

import math

W, H = 1600, 900
X0, X1 = -9.0, 50.0  # street numbers shown, left to right (below Houston Street is negative)
Y0, Y1 = -0.9, 9.8  # avenue index: 0 = Twelfth Avenue, 9 = Third Avenue
LEFT, RIGHT, TOP, BOTTOM = 70, 1530, 120, 820
TILT = -9  # degrees, a nod to the grid's angle to true north


def pos(street: float, avenue: float) -> tuple[float, float]:
    x = LEFT + (street - X0) / (X1 - X0) * (RIGHT - LEFT)
    y = TOP + (avenue - Y0) / (Y1 - Y0) * (BOTTOM - TOP)
    return x, y


# name, street, avenue index, years open, kind
VENUES = [
    ("Tunnel", 27.5, 0.1, 15, "mega"),
    ("Twilo", 27.0, 1.5, 6, "mega"),
    ("Sound Factory", 27.0, 1.5, 6, "dj"),
    ("Roxy", 18.0, 1.6, 29, "mega"),
    ("Limelight", 20.0, 6.0, 13, "mega"),
    ("Danceteria", 21.0, 6.55, 4, "mega"),
    ("Sound Factory Bar", 21.3, 6.95, 5, "dj"),
    ("Palladium", 14.0, 9.25, 12, "mega"),
    ("Club USA", 47.0, 5.2, 2, "mega"),
    ("Cielo", 12.6, 3.3, 15, "dj"),
    ("Paradise Garage", 0.8, 5.6, 10, "dj"),
    ("Area", -6.2, 4.35, 4, "mega"),
    ("Vinyl / Arc", -6.8, 4.75, 8, "dj"),
]
SHELTER = [(-6.8, 4.75), (-6.2, 4.35), (-1.2, 5.3), (-0.2, 5.4), (39.0, 6.6)]  # Hubert, Hudson, Varick, Vandam, W 39th
COLOUR = {"mega": "#f47230", "dj": "#3a9bff"}
LABELS = {
    "Tunnel": (0, -30, "middle"),
    "Sound Factory": (0, 44, "middle"),
    "Roxy": (0, -34, "middle"),
    "Limelight": (-14, -26, "end"),
    "Palladium": (0, -30, "middle"),
    "Club USA": (0, -22, "middle"),
    "Cielo": (0, -28, "middle"),
    "Paradise Garage": (0, 40, "middle"),
    "Area": (-16, -16, "end"),
}

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<defs>",
    '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#070914"/>'
    '<stop offset="1" stop-color="#121026"/></linearGradient>',
    '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="9"/></filter>',
    '<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2"/></filter>',
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#bg)"/>',
    f'<g transform="rotate({TILT} {W / 2} {H / 2})">',
]

# The Hudson: a darker band above Twelfth Avenue.
xa, ya = pos(X0 - 4, Y0 - 3)
xb, yb = pos(X1 + 4, -0.45)
out.append(f'<rect x="{xa:.0f}" y="{ya:.0f}" width="{xb - xa:.0f}" height="{yb - ya:.0f}" fill="#0b1a33" opacity="0.85"/>')

# Streets, one thin line per street, brighter for the crosstown streets the article names.
major = {14, 23, 34, 42}
for s in range(int(X0), int(X1) + 1):
    xa, ya = pos(s, -0.45)
    xb, yb = pos(s, Y1)
    w, op = (1.6, 0.30) if s in major else (0.8, 0.13)
    out.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#9fb3d9" stroke-width="{w}" opacity="{op}"/>')
# Avenues, one line each from Twelfth Avenue to Third Avenue.
for a in range(0, 10):
    xa, ya = pos(X0, a)
    xb, yb = pos(X1, a)
    out.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#9fb3d9" stroke-width="1.3" opacity="0.22"/>')

# Shelter's moves, a dotted gold path through its addresses in the order the essay gives them.
pts = [pos(s, a) for s, a in SHELTER]
cx, cy = pos(22.0, 8.6)  # the long move uptown arcs east of the Chelsea clubs
path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts[:-1]) + f" Q{cx:.1f},{cy:.1f} {pts[-1][0]:.1f},{pts[-1][1]:.1f}"
out.append(f'<path d="{path}" fill="none" stroke="#f2a600" stroke-width="3" stroke-dasharray="3 9" stroke-linecap="round" opacity="0.9"/>')
for x, y in pts:
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#f2a600" opacity="0.95"/>')

# Venues: a blurred halo and a sharp core, area proportional to the years open.
for name, s, a, years, kind in VENUES:
    x, y = pos(s, a)
    r = 6.5 * math.sqrt(years)
    c = COLOUR[kind]
    ring = name == "Sound Factory"
    if ring:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 9:.1f}" fill="none" stroke="{c}" stroke-width="4" opacity="0.95"/>')
        continue
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r * 1.6:.1f}" fill="{c}" opacity="0.45" filter="url(#glow)"/>')
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{c}" opacity="0.92"/>')
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{max(2.5, r * 0.28):.1f}" fill="#fff4e6" opacity="0.85" filter="url(#soft)"/>')

font = 'font-family="Anonymous Pro, monospace" font-size="17" fill="#e9e4f5"'
for name, s, a, years, kind in VENUES:
    if name not in LABELS:
        continue
    x, y = pos(s, a)
    dx, dy, anchor = LABELS[name]
    out.append(f'<text x="{x + dx:.0f}" y="{y + dy:.0f}" text-anchor="{anchor}" {font} opacity="0.78">{name}</text>')
x, y = pos(39.0, 6.6)
gold = 'font-family="Anonymous Pro, monospace" font-size="17" fill="#f2c64d"'
out.append(f'<text x="{x:.0f}" y="{y + 30:.0f}" text-anchor="middle" {gold} opacity="0.9">Shelter</text>')
for s, label in ((14, "14th St"), (23, "23rd St"), (34, "34th St"), (42, "42nd St")):
    x, y = pos(s, Y1)
    small = 'font-family="Anonymous Pro, monospace" font-size="14" fill="#9fb3d9" opacity="0.55"'
    out.append(f'<text x="{x:.0f}" y="{y + 24:.0f}" text-anchor="middle" {small}>{label}</text>')
out.append("</g>")
out.append("</svg>")
with open("new-york-dance-clubs.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
