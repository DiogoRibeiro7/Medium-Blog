"""Header for 'From a Chicago Juice Bar to the World': a taped radio mix whose
ribbon unspools across the canvas through the cities that carried house."""
import math

W, H = 1600, 900
BG, CREAM, ORANGE, INK, TAPE, TEAL = "#0F4C5C", "#F4E9D3", "#E8663D", "#1B1B1F", "#5A3A22", "#5FB3B3"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', "<defs>",
       '<filter id="sh" x="-20%" y="-20%" width="140%" height="140%">'
       '<feDropShadow dx="8" dy="12" stdDeviation="10" flood-color="#000" flood-opacity="0.35"/></filter>',
       "</defs>", f'<rect width="{W}" height="{H}" fill="{BG}"/>']
# faint radio waves behind the cassette
for k, r in enumerate((260, 330, 400, 470)):
    out.append(f'<circle cx="420" cy="470" r="{r}" fill="none" stroke="{TEAL}" stroke-width="3" '
               f'opacity="{0.28 - 0.05 * k:.2f}"/>')
# ribbon path from the left reel through the cities
stops = [("CHICAGO", 760, 300), ("LONDON", 980, 200), ("IBIZA", 1180, 360),
         ("MANCHESTER", 1000, 560), ("NEW YORK", 1260, 700), ("PARIS", 1460, 470)]
path = "M455,452 C560,420 640,330 760,300 S900,170 980,200 S1150,290 1180,360 " \
       "S1080,540 1000,560 S1120,720 1260,700 S1420,560 1460,470 S1520,330 1600,300"
out.append(f'<path d="{path}" fill="none" stroke="#000" stroke-opacity="0.25" stroke-width="16" '
           f'transform="translate(6,8)"/>')
out.append(f'<path d="{path}" fill="none" stroke="{TAPE}" stroke-width="14" stroke-linecap="round"/>')
out.append(f'<path d="{path}" fill="none" stroke="#8A5E3B" stroke-width="3" stroke-linecap="round" opacity="0.8"/>')
for name, x, y in stops:
    out.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{ORANGE}" stroke="{CREAM}" stroke-width="5"/>')
    dy = -32 if name not in ("MANCHESTER", "NEW YORK") else 52
    out.append(f'<text x="{x}" y="{y + dy}" text-anchor="middle" font-family="Archivo Black" font-size="27" '
               f'letter-spacing="2" fill="{CREAM}">{name}</text>')
# cassette (generic, no brand)
cx, cy, cw, ch = 420, 470, 520, 330
x0, y0 = cx - cw / 2, cy - ch / 2
out.append(f'<g filter="url(#sh)" transform="rotate(-6 {cx} {cy})">')
out.append(f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="22" fill="{INK}"/>')
out.append(f'<rect x="{x0 + 28}" y="{y0 + 26}" width="{cw - 56}" height="{ch - 110}" rx="10" fill="{CREAM}"/>')
out.append(f'<rect x="{x0 + 28}" y="{y0 + 26}" width="{cw - 56}" height="42" rx="10" fill="{ORANGE}"/>')
out.append(f'<rect x="{x0 + 28}" y="{y0 + 52}" width="{cw - 56}" height="16" fill="{ORANGE}"/>')
out.append(f'<text x="{x0 + 52}" y="{y0 + 58}" font-family="Archivo Black" font-size="22" fill="{CREAM}" '
           f'letter-spacing="2">SATURDAY NIGHT MIX</text>')
out.append(f'<text x="{x0 + cw - 52}" y="{y0 + 58}" text-anchor="end" font-family="Archivo Black" '
           f'font-size="22" fill="{CREAM}">A</text>')
for k in range(3):
    out.append(f'<line x1="{x0 + 52}" y1="{y0 + 100 + 22 * k}" x2="{x0 + cw - 52}" y2="{y0 + 100 + 22 * k}" '
               f'stroke="#C9BCA3" stroke-width="2"/>')
out.append(f'<text x="{x0 + 56}" y="{y0 + 118}" font-family="Anonymous Pro" font-size="25" '
           f'fill="{INK}">FM 102.7 - CHICAGO</text>')
# window with reels
wx, wy, ww, wh = cx - 150, y0 + 150, 300, 80
out.append(f'<rect x="{wx}" y="{wy}" width="{ww}" height="{wh}" rx="40" fill="#2E2A26"/>')
for rx_, tape_r in ((cx - 95, 34), (cx + 95, 22)):
    out.append(f'<circle cx="{rx_}" cy="{wy + wh / 2}" r="{tape_r}" fill="{TAPE}"/>')
    out.append(f'<circle cx="{rx_}" cy="{wy + wh / 2}" r="15" fill="{CREAM}"/>')
    for a in range(6):
        ang = math.radians(60 * a)
        out.append(f'<line x1="{rx_}" y1="{wy + wh / 2}" x2="{rx_ + 11 * math.cos(ang):.1f}" '
                   f'y2="{wy + wh / 2 + 11 * math.sin(ang):.1f}" stroke="{INK}" stroke-width="3"/>')
# bottom trapezoid and screws
out.append(f'<path d="M{x0 + 110},{y0 + ch} L{x0 + 140},{y0 + ch - 62} L{x0 + cw - 140},{y0 + ch - 62} '
           f'L{x0 + cw - 110},{y0 + ch} Z" fill="#2E2A26"/>')
for sx, sy in ((x0 + 16, y0 + 16), (x0 + cw - 16, y0 + 16), (x0 + 16, y0 + ch - 16), (x0 + cw - 16, y0 + ch - 16)):
    out.append(f'<circle cx="{sx}" cy="{sy}" r="7" fill="#55504A"/>')
out.append("</g>")
out.append("</svg>")
open("house-music-goes-global.svg", "w").write("".join(out))
