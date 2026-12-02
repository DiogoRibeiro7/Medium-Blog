"""Header for 'Who Built House and Techno, and Who Earns From Them Now': a white-label
twelve-inch whose label names where the music was made, and whose grooves are
coloured by where the top DJ earnings went (Forbes top ten, 2012-2019, by country
of the act, shares from the Medium-Blog house-techno-origins companion output)."""
import math

W, H = 1600, 900
CX, CY = 800, 450
R_OUT, R_LAB = 400, 128
# Forbes top-ten earnings 2012-2019 by country of the act (share of $2,007.5m)
SHARES = [("USA", 35.2, "#257de0"), ("NLD", 21.6, "#f47230"), ("GBR", 18.6, "#00b894"),
          ("FRA", 9.8, "#f2a600"), ("OTHER", 14.8, "#9a9a9a")]
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', "<defs>",
       '<radialGradient id="bg" cx="50%" cy="50%" r="70%"><stop offset="0" stop-color="#1D1D22"/>'
       '<stop offset="1" stop-color="#0B0B0D"/></radialGradient>',
       '<linearGradient id="sheen" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0"/>'
       '<stop offset="0.5" stop-color="#FFFFFF" stop-opacity="0.10"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/>'
       '</linearGradient>',
       '<filter id="sh" x="-20%" y="-20%" width="140%" height="140%">'
       '<feDropShadow dx="0" dy="14" stdDeviation="18" flood-color="#000" flood-opacity="0.6"/></filter>',
       "</defs>", f'<rect width="{W}" height="{H}" fill="url(#bg)"/>',
       f'<circle cx="{CX}" cy="{CY}" r="{R_OUT}" fill="#111114" filter="url(#sh)"/>']


def wedge(a0, a1, r0, r1, color, op):
    p = [(CX + r1 * math.cos(a0), CY + r1 * math.sin(a0)), (CX + r1 * math.cos(a1), CY + r1 * math.sin(a1)),
         (CX + r0 * math.cos(a1), CY + r0 * math.sin(a1)), (CX + r0 * math.cos(a0), CY + r0 * math.sin(a0))]
    large = 1 if a1 - a0 > math.pi else 0
    return (f'<path d="M{p[0][0]:.1f},{p[0][1]:.1f} A{r1},{r1} 0 {large} 1 {p[1][0]:.1f},{p[1][1]:.1f} '
            f'L{p[2][0]:.1f},{p[2][1]:.1f} A{r0},{r0} 0 {large} 0 {p[3][0]:.1f},{p[3][1]:.1f} Z" '
            f'fill="{color}" opacity="{op}"/>')


a = -math.pi / 2
for _, share, color in SHARES:
    a1 = a + 2 * math.pi * share / 100
    out.append(wedge(a, a1, R_LAB + 22, R_OUT - 18, color, 0.72))
    a = a1
# separating hairlines between countries
a = -math.pi / 2
for _, share, _c in SHARES:
    out.append(f'<line x1="{CX + (R_LAB + 22) * math.cos(a):.1f}" y1="{CY + (R_LAB + 22) * math.sin(a):.1f}" '
               f'x2="{CX + (R_OUT - 14) * math.cos(a):.1f}" y2="{CY + (R_OUT - 14) * math.sin(a):.1f}" '
               f'stroke="#111114" stroke-width="4"/>')
    a += 2 * math.pi * share / 100
# grooves
r = R_LAB + 24
while r < R_OUT - 14:
    out.append(f'<circle cx="{CX}" cy="{CY}" r="{r}" fill="none" stroke="#000" stroke-width="2.2" stroke-opacity="0.55"/>')
    r += 5
out.append(f'<circle cx="{CX}" cy="{CY}" r="{R_LAB + 22}" fill="none" stroke="#111114" stroke-width="6"/>')
out.append(f'<circle cx="{CX}" cy="{CY}" r="{R_OUT - 7}" fill="none" stroke="#111114" stroke-width="14"/>')
# sheen
out.append(f'<circle cx="{CX}" cy="{CY}" r="{R_OUT - 14}" fill="url(#sheen)"/>')
# white label
out.append(f'<circle cx="{CX}" cy="{CY}" r="{R_LAB}" fill="#F5F2EA"/>')
out.append(f'<text x="{CX}" y="{CY - 62}" text-anchor="middle" font-family="DM Sans" font-weight="700" '
           f'font-size="19" letter-spacing="4" fill="#6E6A62">MADE IN</text>')
for city, y in (("CHICAGO", CY - 26), ("DETROIT", CY + 40), ("NEW YORK", CY + 70)):
    out.append(f'<text x="{CX}" y="{y}" text-anchor="middle" font-family="Archivo Black" '
               f'font-size="25" fill="#1B1B1F">{city}</text>')
out.append(f'<text x="{CX}" y="{CY + 100}" text-anchor="middle" font-family="DM Sans" font-weight="700" '
           f'font-size="17" letter-spacing="3" fill="#6E6A62">1977 – 1988</text>')
out.append(f'<circle cx="{CX}" cy="{CY}" r="8" fill="#0B0B0D"/>')
# tonearm
px, py = 1330, 150
out.append(f'<circle cx="{px}" cy="{py}" r="46" fill="#2A2A30" filter="url(#sh)"/>')
out.append(f'<circle cx="{px}" cy="{py}" r="22" fill="#4A4A52"/>')
out.append(f'<path d="M{px},{py} L{px - 40},{py + 300} L{px - 190},{py + 470}" fill="none" stroke="#C9C9CF" '
           f'stroke-width="14" stroke-linecap="round" stroke-linejoin="round" filter="url(#sh)"/>')
out.append(f'<g transform="rotate(42 {px - 190} {py + 470})"><rect x="{px - 222}" y="{py + 455}" width="64" height="34" '
           f'rx="5" fill="#2A2A30"/></g>')
out.append("</svg>")
open("house-techno-origins.svg", "w").write("".join(out))
