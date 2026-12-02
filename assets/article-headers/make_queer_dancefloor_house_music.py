"""Header for 'How Queer Dancefloors Shaped House Music': a mirror ball over an
empty dancefloor, with the stepladder Levan climbed to clean it. No people."""
import math
import random

random.seed(3)
W, H = 1600, 900
CX, CY, R = 800, 250, 140
COLS = ["#FF4FA3", "#3FD0FF", "#FFB23F", "#9B6BFF", "#FFFFFF"]
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', "<defs>",
       '<radialGradient id="room" cx="50%" cy="30%" r="80%"><stop offset="0" stop-color="#2B1446"/>'
       '<stop offset="0.6" stop-color="#150B26"/><stop offset="1" stop-color="#08060F"/></radialGradient>',
       '<linearGradient id="floor" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1B1030"/>'
       '<stop offset="1" stop-color="#0A0714"/></linearGradient>',
       '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>',
       '<filter id="bigglow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="40"/></filter>',
       f'<clipPath id="ball"><circle cx="{CX}" cy="{CY}" r="{R}"/></clipPath>', "</defs>",
       f'<rect width="{W}" height="{H}" fill="url(#room)"/>',
       f'<path d="M0,640 L{W},640 L{W},{H} L0,{H} Z" fill="url(#floor)"/>']
# beams
for k in range(9):
    ang = math.radians(random.uniform(20, 160))
    tx = CX + 1400 * math.cos(ang)
    ty = CY + 1400 * math.sin(ang)
    spread = random.uniform(16, 40)
    c = random.choice(COLS[:4])
    nx, ny = -math.sin(ang), math.cos(ang)
    out.append(f'<path d="M{CX},{CY} L{tx + nx * spread:.0f},{ty + ny * spread:.0f} '
               f'L{tx - nx * spread:.0f},{ty - ny * spread:.0f} Z" fill="{c}" opacity="0.07"/>')
# light spots on floor and walls
for _ in range(170):
    x = random.uniform(0, W)
    if random.random() < 0.55:
        y = random.uniform(650, H)
        rx = random.uniform(5, 16) * (0.6 + (y - 640) / 400)
        ry = rx * 0.35
    else:
        y = random.uniform(20, 620)
        rx = random.uniform(3, 9)
        ry = rx * random.uniform(0.6, 1.0)
    if (x - CX) ** 2 + (y - CY) ** 2 < (R + 30) ** 2:
        continue
    c = random.choice(COLS)
    out.append(f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{c}" '
               f'opacity="{random.uniform(0.35, 0.9):.2f}" filter="url(#glow)"/>')
    out.append(f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{rx * 0.45:.1f}" ry="{ry * 0.45:.1f}" fill="{c}" opacity="0.95"/>')
# halo, cord, ball
out.append(f'<circle cx="{CX}" cy="{CY}" r="{R + 50}" fill="#B98CFF" opacity="0.25" filter="url(#bigglow)"/>')
out.append(f'<line x1="{CX}" y1="0" x2="{CX}" y2="{CY - R}" stroke="#7E7A88" stroke-width="4"/>')
out.append(f'<g clip-path="url(#ball)"><circle cx="{CX}" cy="{CY}" r="{R}" fill="#3A3646"/>')
nlat, nlon = 16, 22
light = (-0.5, -0.6, 0.62)
for i in range(nlat):
    t0 = -math.pi / 2 + math.pi * i / nlat
    t1 = -math.pi / 2 + math.pi * (i + 1) / nlat
    for j in range(nlon):
        p0 = -math.pi / 2 + math.pi * j / nlon
        p1 = -math.pi / 2 + math.pi * (j + 1) / nlon
        pts = []
        for t, p in ((t0, p0), (t0, p1), (t1, p1), (t1, p0)):
            pts.append((CX + R * math.cos(t) * math.sin(p), CY + R * math.sin(t)))
        tm, pm = (t0 + t1) / 2, (p0 + p1) / 2
        n = (math.cos(tm) * math.sin(pm), math.sin(tm), math.cos(tm) * math.cos(pm))
        lam = max(0.0, sum(a * b for a, b in zip(n, light)))
        g = int(60 + 150 * lam + random.uniform(-25, 25))
        fill = f"rgb({g},{g},{min(255, g + 12)})"
        if random.random() < 0.07:
            fill = random.choice(COLS)
        if random.random() < 0.04:
            fill = "#FFFFFF"
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"
        out.append(f'<path d="{d}" fill="{fill}" stroke="#1C1A24" stroke-width="1.2"/>')
out.append("</g>")
for _ in range(7):  # sparkles
    a = random.uniform(0, 2 * math.pi)
    rr = random.uniform(0.2, 0.9) * R
    x, y = CX + rr * math.cos(a), CY + rr * math.sin(a)
    s = random.uniform(10, 22)
    out.append(f'<path d="M{x - s:.0f},{y:.0f} L{x + s:.0f},{y:.0f} M{x:.0f},{y - s:.0f} L{x:.0f},{y + s:.0f}" '
               f'stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round" opacity="0.9"/>')
# stepladder under the ball
lx, top, base = CX + 40, 470, 800
ink = "#06040A"
out.append(f'<g stroke="{ink}" stroke-linecap="round">'
           f'<line x1="{lx - 20}" y1="{top}" x2="{lx - 110}" y2="{base}" stroke-width="14"/>'
           f'<line x1="{lx + 20}" y1="{top}" x2="{lx + 105}" y2="{base}" stroke-width="14"/>'
           f'<line x1="{lx - 22}" y1="{top - 4}" x2="{lx + 22}" y2="{top - 4}" stroke-width="16"/>')
for k in range(1, 6):
    y = top + (base - top) * k / 6
    xl = (lx - 20) + (-90) * k / 6
    xr = (lx + 20) + 85 * k / 6
    out.append(f'<line x1="{xl + 4:.0f}" y1="{y:.0f}" x2="{lx - 4 + (xl - lx) * 0.15:.0f}" y2="{y:.0f}" stroke-width="9"/>')
out.append(f'<line x1="{lx - 70}" y1="{(top + base) / 2 + 40:.0f}" x2="{lx + 66}" y2="{(top + base) / 2 + 40:.0f}" stroke-width="4"/>')
out.append("</g>")
# rim light on the ladder
out.append(f'<line x1="{lx - 26}" y1="{top + 4}" x2="{lx - 114}" y2="{base - 4}" stroke="#9B6BFF" stroke-width="2" opacity="0.6"/>')
out.append("</svg>")
open("queer-dancefloor-house-music.svg", "w").write("".join(out))
