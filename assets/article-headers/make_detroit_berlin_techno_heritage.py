"""Header for 'Detroit Made Techno, Berlin Holds Its Heritage': a bank-vault door stands open on
a wall of broken safe-deposit boxes. Inside the round vault, a twelve-inch record whose label reads
Detroit 1988. On the swung-open door, a brass plate reads Heritage, Berlin 2024. Orange for Detroit
and blue for Berlin, as in the companion's figures."""

import math

W, H = 1600, 900
VX, VY, VR = 620, 450, 300  # vault opening
DX, DY, DR = 1265, 450, 250  # the door, swung open beside the vault
ORANGE, BLUE, BRASS = "#f47230", "#257de0", "#c9a24a"

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    "<defs>",
    '<linearGradient id="wall" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1a1e24"/><stop offset="1" stop-color="#0e1115"/></linearGradient>',
    '<radialGradient id="glow" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#f6b37a" stop-opacity="0.55"/>'
    '<stop offset="0.55" stop-color="#f47230" stop-opacity="0.18"/><stop offset="1" stop-color="#0b0d10" stop-opacity="0"/></radialGradient>',
    '<linearGradient id="steel" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#9aa3ad"/><stop offset="0.45" stop-color="#5d666f"/>'
    '<stop offset="1" stop-color="#2c3238"/></linearGradient>',
    '<linearGradient id="steel2" x1="1" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7d8792"/><stop offset="1" stop-color="#3a4148"/></linearGradient>',
    '<linearGradient id="edge" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#2a3036"/><stop offset="1" stop-color="#4b535b"/></linearGradient>',
    '<linearGradient id="brass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e2c27a"/><stop offset="1" stop-color="#9c7a2e"/></linearGradient>',
    '<filter id="sh" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="16" stdDeviation="18" flood-color="#000" flood-opacity="0.65"/></filter>',
    f'<clipPath id="hole"><circle cx="{VX}" cy="{VY}" r="{VR - 34}"/></clipPath>',
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="url(#wall)"/>',
]

# Wall of safe-deposit boxes; a few hang open, as they did in the Tresor vault.
bw, bh, gap = 92, 58, 8
random_open = {(1, 2), (3, 14), (6, 1), (10, 3), (12, 12), (2, 9), (8, 15), (13, 6), (5, 12), (0, 16)}
for row in range(0, H // (bh + gap) + 1):
    for col in range(0, W // (bw + gap) + 1):
        x, y = 6 + col * (bw + gap), 6 + row * (bh + gap)
        if (row, col) in random_open:
            out.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="3" fill="#07080a" stroke="#2a2f35" stroke-width="2"/>')
            out.append(f'<polygon points="{x},{y} {x - 22},{y + 9} {x - 22},{y + bh - 9} {x},{y + bh}" fill="#2b3036" stroke="#3a4047" stroke-width="1.5"/>')
        else:
            out.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="3" fill="#20252b" stroke="#30363d" stroke-width="2"/>')
            out.append(f'<circle cx="{x + bw - 16}" cy="{y + bh / 2}" r="4" fill="#3c434a"/>')
            out.append(f'<rect x="{x + bw - 17.5}" y="{y + bh / 2}" width="3" height="8" fill="#3c434a"/>')
# Darken the wall so the vault and the door carry the picture.
out.append(f'<rect width="{W}" height="{H}" fill="#0b0d10" opacity="0.38"/>')

# The round vault: a thick steel frame with bolt sockets, a dark interior with warm light.
out.append(f'<circle cx="{VX}" cy="{VY}" r="{VR + 18}" fill="#0a0b0d" filter="url(#sh)"/>')
out.append(f'<circle cx="{VX}" cy="{VY}" r="{VR}" fill="url(#steel)"/>')
out.append(f'<circle cx="{VX}" cy="{VY}" r="{VR - 34}" fill="#0b0d10"/>')
for k in range(24):
    a = 2 * math.pi * k / 24
    bx, by = VX + (VR - 17) * math.cos(a), VY + (VR - 17) * math.sin(a)
    out.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="6.5" fill="#22272c" stroke="#7d8690" stroke-width="1.5"/>')
out.append(f'<g clip-path="url(#hole)"><circle cx="{VX}" cy="{VY}" r="{VR - 34}" fill="url(#glow)"/>')
# Shelf inside the vault.
out.append(f'<rect x="{VX - 230}" y="{VY + 196}" width="460" height="16" fill="#3a2a1f"/>')
out.append(f'<rect x="{VX - 230}" y="{VY + 212}" width="460" height="60" fill="#120d0a" opacity="0.9"/>')
out.append("</g>")

# The record, standing on the shelf.
RX, RY, RR, RL = VX, VY + 8, 188, 78
out.append(f'<circle cx="{RX}" cy="{RY}" r="{RR}" fill="#0c0c0e" filter="url(#sh)"/>')
for r in range(RL + 14, RR - 4, 6):
    out.append(f'<circle cx="{RX}" cy="{RY}" r="{r}" fill="none" stroke="#1f1f24" stroke-width="1.6"/>')
out.append(
    f'<path d="M{RX - RR * 0.72:.1f},{RY - RR * 0.55:.1f} A{RR},{RR} 0 0 1 {RX + RR * 0.2:.1f},{RY - RR * 0.96:.1f}" '
    'fill="none" stroke="#ffffff" stroke-opacity="0.13" stroke-width="16"/>'
)
out.append(f'<circle cx="{RX}" cy="{RY}" r="{RL}" fill="{ORANGE}"/>')
out.append(f'<circle cx="{RX}" cy="{RY}" r="{RL - 6}" fill="none" stroke="#ffffff" stroke-opacity="0.35" stroke-width="1.5"/>')
out.append(f'<text x="{RX}" y="{RY - 24}" text-anchor="middle" font-family="DM Sans" font-weight="700" font-size="21" fill="#1b1209" letter-spacing="2">DETROIT</text>')
out.append(f'<text x="{RX}" y="{RY + 40}" text-anchor="middle" font-family="Anonymous Pro" font-weight="700" font-size="24" fill="#1b1209">1988</text>')
out.append(f'<circle cx="{RX}" cy="{RY}" r="6" fill="#0b0d10"/>')

# The door, swung open beside the vault: its thickness first, then its face.
out.append(f'<circle cx="{DX + 16}" cy="{DY + 10}" r="{DR}" fill="#1c2024" filter="url(#sh)"/>')
out.append(f'<circle cx="{DX + 8}" cy="{DY + 5}" r="{DR}" fill="url(#edge)"/>')
out.append(f'<g transform="translate({DX},{DY})">')
out.append(f'<circle cx="0" cy="0" r="{DR}" fill="url(#steel2)" stroke="#262b30" stroke-width="5"/>')
out.append(f'<circle cx="0" cy="0" r="{DR - 34}" fill="none" stroke="#2f353b" stroke-width="4"/>')
for k in range(16):
    a = 2 * math.pi * k / 16
    out.append(f'<circle cx="{(DR - 17) * math.cos(a):.1f}" cy="{(DR - 17) * math.sin(a):.1f}" r="7" fill="#5a636c" stroke="#2a3035" stroke-width="2"/>')
# Wheel handle.
out.append('<circle cx="0" cy="45" r="82" fill="none" stroke="#c8ced4" stroke-width="11"/>')
for k in range(6):
    a = 2 * math.pi * k / 6 + math.pi / 6
    out.append(f'<line x1="0" y1="45" x2="{82 * math.cos(a):.1f}" y2="{45 + 82 * math.sin(a):.1f}" stroke="#c8ced4" stroke-width="9" stroke-linecap="round"/>')
out.append('<circle cx="0" cy="45" r="19" fill="#8b949d" stroke="#e1e5e9" stroke-width="4"/>')
# Brass plate.
out.append('<rect x="-138" y="-182" width="276" height="96" rx="8" fill="url(#brass)" stroke="#6e5420" stroke-width="3"/>')
for sx in (-124, 124):
    for sy in (-168, -100):
        out.append(f'<circle cx="{sx}" cy="{sy}" r="4.5" fill="#6e5420"/>')
out.append('<text x="0" y="-139" text-anchor="middle" font-family="DM Sans" font-weight="700" font-size="36" fill="#2b2008" letter-spacing="3">HERITAGE</text>')
out.append('<text x="0" y="-102" text-anchor="middle" font-family="Anonymous Pro" font-weight="700" font-size="27" fill="#2b2008">BERLIN 2024</text>')
out.append("</g>")
# Hinges from the vault frame to the door, and a thin blue reflection on the door's rim.
for hy in (DY - 150, DY + 110):
    out.append(f'<rect x="{VX + VR - 10}" y="{hy}" width="{DX - DR - VX - VR + 30}" height="40" rx="6" fill="#4b535b" stroke="#262b30" stroke-width="3"/>')
out.append(
    f'<path d="M{DX + DR * math.cos(-1.1):.1f},{DY + DR * math.sin(-1.1):.1f} A{DR},{DR} 0 0 1 {DX + DR * math.cos(1.1):.1f},{DY + DR * math.sin(1.1):.1f}" '
    f'fill="none" stroke="{BLUE}" stroke-opacity="0.6" stroke-width="5"/>'
)
out.append("</svg>")

with open("detroit-berlin-techno-heritage.svg", "w") as f:
    f.write("\n".join(out))
