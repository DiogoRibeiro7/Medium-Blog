"""Header for the Arday essay: two identical letters, both stamped CLEARED.
One is untouched; the other is covered in red pen, highlighter and queries."""
import math
import random

random.seed(7)
W, H = 1600, 900
DESK, PAPER, TEXT, RED, HL, GREEN = "#1E2127", "#FBF9F4", "#C9C4BA", "#D33A2C", "#F7D84A", "#1F8A5B"
SW, SH = 500, 660  # sheet size


def jitter_path(points, j=1.6):
    pts = [(x + random.uniform(-j, j), y + random.uniform(-j, j)) for x, y in points]
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f} "
    for a, b in zip(pts[1:-1:2], pts[2::2]):
        d += f"Q{a[0]:.1f},{a[1]:.1f} {b[0]:.1f},{b[1]:.1f} "
    return d


def pen(d, w=4.0, color=RED, op=0.92):
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{op}"/>')


def ellipse_scribble(cx, cy, rx, ry, turns=1.15):
    n = 40
    pts = []
    for k in range(n + 1):
        t = 2 * math.pi * turns * k / n + 0.3
        r = 1 + 0.06 * math.sin(3 * t)
        pts.append((cx + rx * r * math.cos(t), cy + ry * r * math.sin(t)))
    return pen(jitter_path(pts, 1.2), 3.6)


def underline(x0, x1, y, wavy=False):
    n = 14
    pts = [(x0 + (x1 - x0) * k / n, y + (4 * math.sin(k * 1.7) if wavy else random.uniform(-1.5, 1.5)))
           for k in range(n + 1)]
    return pen(jitter_path(pts, 0.8), 3.4)


def question(x, y, s=1.0):
    d = (f"M{x - 9 * s:.1f},{y - 10 * s:.1f} Q{x - 8 * s:.1f},{y - 24 * s:.1f} {x + 3 * s:.1f},{y - 24 * s:.1f} "
         f"Q{x + 14 * s:.1f},{y - 23 * s:.1f} {x + 12 * s:.1f},{y - 11 * s:.1f} "
         f"Q{x + 10 * s:.1f},{y - 3 * s:.1f} {x + 1 * s:.1f},{y + 3 * s:.1f} L{x + 1 * s:.1f},{y + 10 * s:.1f}")
    dot = f'<circle cx="{x + 1 * s:.1f}" cy="{y + 20 * s:.1f}" r="{3.2 * s:.1f}" fill="{RED}"/>'
    return pen(d, 4.2) + dot


def arrow(x0, y0, x1, y1):
    mx, my = (x0 + x1) / 2 + 18, (y0 + y1) / 2 - 14
    d = f"M{x0:.1f},{y0:.1f} Q{mx:.1f},{my:.1f} {x1:.1f},{y1:.1f}"
    ang = math.atan2(y1 - my, x1 - mx)
    h1 = (x1 - 14 * math.cos(ang - 0.45), y1 - 14 * math.sin(ang - 0.45))
    h2 = (x1 - 14 * math.cos(ang + 0.45), y1 - 14 * math.sin(ang + 0.45))
    d += f" M{h1[0]:.1f},{h1[1]:.1f} L{x1:.1f},{y1:.1f} L{h2[0]:.1f},{h2[1]:.1f}"
    return pen(d, 3.6)


# shared text layout, in sheet coordinates
random.seed(11)
LINES = []
y = 150
for para in (6, 5, 4):
    for i in range(para):
        w = 400 if i < para - 1 else random.randint(190, 300)
        LINES.append((50, y, w - random.randint(0, 25)))
        y += 25
    y += 18


def sheet_body():
    out = [f'<rect width="{SW}" height="{SH}" rx="3" fill="{PAPER}"/>',
           '<rect x="50" y="56" width="210" height="15" rx="3" fill="#3A3D45"/>',
           f'<rect x="50" y="86" width="140" height="9" rx="3" fill="{TEXT}"/>',
           f'<rect x="330" y="56" width="120" height="9" rx="3" fill="{TEXT}"/>']
    out += [f'<rect x="{x}" y="{yy}" width="{w}" height="8" rx="3" fill="{TEXT}"/>' for x, yy, w in LINES]
    out.append(stamp(330, 585))
    return "".join(out)


def stamp(cx, cy):
    return (f'<g transform="translate({cx},{cy}) rotate(-9)" opacity="0.9">'
            f'<rect x="-120" y="-34" width="240" height="68" rx="9" fill="none" stroke="{GREEN}" stroke-width="5"/>'
            f'<text x="0" y="15" text-anchor="middle" font-family="Archivo Black" font-size="40" '
            f'letter-spacing="4" fill="{GREEN}">CLEARED</text></g>')


def scrutiny():
    out = []
    # highlighter over several lines
    for idx in (1, 4, 7, 12):
        x, yy, w = LINES[idx]
        out.append(f'<rect x="{x - 4}" y="{yy - 7}" width="{w * 0.8:.0f}" height="20" fill="{HL}" opacity="0.5"/>')
    # circles, underlines, strikethroughs
    x, yy, w = LINES[2]
    out.append(ellipse_scribble(x + 120, yy + 4, 70, 17))
    x, yy, w = LINES[6]
    out.append(ellipse_scribble(x + 280, yy + 4, 80, 18))
    x, yy, w = LINES[9]
    out.append(ellipse_scribble(x + 90, yy + 4, 60, 16))
    for idx, wavy in ((3, True), (8, False), (10, True), (13, False)):
        x, yy, w = LINES[idx]
        out.append(underline(x, x + w * 0.9, yy + 14, wavy))
    for idx in (5, 11):
        x, yy, w = LINES[idx]
        out.append(pen(jitter_path([(x + 10, yy + 4), (x + 140, yy + 2), (x + 270, yy + 5), (x + 330, yy + 3), (x + 380, yy + 4)], 0.8), 3.4))
    # margin marks
    out.append(question(22, LINES[2][1] + 2, 0.9))
    out.append(question(22, LINES[9][1] + 2, 0.9))
    out.append(question(472, LINES[6][1] + 2, 0.9))
    out.append(pen(jitter_path([(470, 210), (478, 236), (470, 262), (478, 288), (470, 314)], 1.0), 3.6))
    out.append(arrow(470, LINES[13][1] - 30, 420, LINES[12][1] + 4))
    # the verdict itself is queried
    out.append(ellipse_scribble(330, 585, 150, 52, 1.2))
    out.append(question(475, 560, 1.1))
    out.append(question(500, 560, 1.1))
    return "".join(out)


def sticky(x, y, rot):
    lines = "".join(pen(jitter_path([(18, 34 + 22 * k), (60, 32 + 22 * k), (100, 35 + 22 * k), (130, 33 + 22 * k), (142 - 20 * (k == 3), 34 + 22 * k)], 1.0), 3.2)
                    for k in range(4))
    return (f'<g transform="translate({x},{y}) rotate({rot})">'
            f'<rect width="160" height="150" fill="#F4CF4C" filter="url(#soft)"/>{lines}</g>')


def magnifier(cx, cy, r, ang):
    hx = cx + (r + 8) * math.cos(ang)
    hy = cy + (r + 8) * math.sin(ang)
    ex = cx + (r + 150) * math.cos(ang)
    ey = cy + (r + 150) * math.sin(ang)
    return (f'<g filter="url(#shadow)">'
            f'<line x1="{hx:.1f}" y1="{hy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#15171B" stroke-width="30" stroke-linecap="round"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#DDEBF2" fill-opacity="0.18" stroke="#2A2D33" stroke-width="16"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r - 8}" fill="none" stroke="#8A9099" stroke-width="2"/>'
            f'<path d="M{cx - r * 0.55:.1f},{cy - r * 0.35:.1f} A{r * 0.6:.1f},{r * 0.6:.1f} 0 0 1 {cx - r * 0.1:.1f},{cy - r * 0.62:.1f}" '
            f'fill="none" stroke="#FFFFFF" stroke-width="6" stroke-linecap="round" opacity="0.7"/></g>')


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<defs>',
       '<radialGradient id="desk" cx="50%" cy="45%" r="75%"><stop offset="0" stop-color="#2C3038"/>'
       f'<stop offset="1" stop-color="{DESK}"/></radialGradient>',
       '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">'
       '<feDropShadow dx="10" dy="16" stdDeviation="14" flood-color="#000" flood-opacity="0.45"/></filter>',
       '<filter id="soft" x="-20%" y="-20%" width="140%" height="140%">'
       '<feDropShadow dx="4" dy="6" stdDeviation="5" flood-color="#000" flood-opacity="0.25"/></filter>',
       '</defs>',
       f'<rect width="{W}" height="{H}" fill="url(#desk)"/>']
# left: scrutinised letter
svg.append(f'<g transform="translate(250,120) rotate(-4 {SW / 2} {SH / 2})"><g filter="url(#shadow)">'
           f'<rect width="{SW}" height="{SH}" rx="3" fill="{PAPER}"/></g>{sheet_body()}{scrutiny()}'
           f'{sticky(380, -40, 9)}</g>')
# right: untouched letter
svg.append(f'<g transform="translate(860,110) rotate(3 {SW / 2} {SH / 2})"><g filter="url(#shadow)">'
           f'<rect width="{SW}" height="{SH}" rx="3" fill="{PAPER}"/></g>{sheet_body()}</g>')
# magnifier over the scrutinised letter
svg.append(magnifier(430, 470, 105, math.radians(130)))
svg.append('</svg>')
open('arday-burden-of-proof.svg', 'w').write(''.join(svg))
