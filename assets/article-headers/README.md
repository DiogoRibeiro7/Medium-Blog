# Article header images

Original header illustrations for essays published on Medium. Each image is drawn by a small Python script that writes an SVG, which is then rendered to a 1600×900 PNG. No photographs, no real people and no logos are used.

| Image | Article | Script |
|---|---|---|
| `san-francisco-dance-floor.png` | From Hi-NRG to the Desert: AIDS, Raves and Two Tech Booms on San Francisco's Dance Floors, 1977-2019 | `make_san_francisco_dance_floor.py` |
| `new-york-dance-clubs.png` | Licences, Leases and Parties: New York's Dance Clubs from the Paradise Garage to Twilo, 1987-2001 | `make_new_york_dance_clubs.py` |
| `portugal-rave-decade.png` | Portugal's Rave Decade, 1993-2001: Kaos Records, the Castle Raves and the Generation That Filled Them | `make_portugal_rave_decade.py` |
| `ibiza-history.png` | Ibiza from 1960 to 2025, Measured in Beds, Flights and Club Tickets | `make_ibiza_history.py` |
| `arday-burden-of-proof.png` | The Jason Arday Case and the Unequal Burden of Proof | `make_arday_burden_of_proof.py` |
| `queer-dancefloor-house-music.png` | How Queer Dancefloors Shaped House Music | `make_queer_dancefloor_house_music.py` |
| `house-music-goes-global.png` | From a Chicago Juice Bar to the World | `make_house_music_goes_global.py` |
| `house-techno-origins.png` | Who Built House and Techno, and Who Earns From Them Now | `make_house_techno_origins.py` |
| `detroit-berlin-techno-heritage.png` | Detroit Made Techno, Berlin Holds Its Heritage | `make_detroit_berlin_techno_heritage.py` |

The vinyl record in `house-techno-origins.png` is coloured by the shares of Forbes top-ten DJ earnings for 2012–2019 by country of the act, as printed by the [`house-techno-origins`](../../house-techno-origins) companion: United States 35.2%, Netherlands 21.6%, United Kingdom 18.6%, France 9.8%, all others 14.8%.

In `detroit-berlin-techno-heritage.png` the record's label is orange for Detroit and the door's rim blue for Berlin, the two colours of the [`detroit-berlin-techno-heritage`](../../detroit-berlin-techno-heritage) companion's figures.

## Rebuild

The scripts use only the Python standard library. Rendering needs `rsvg-convert` (librsvg) and the fonts Archivo Black, DM Sans and Anonymous Pro.

```bash
cd assets/article-headers
for name in arday_burden_of_proof queer_dancefloor_house_music house_music_goes_global house_techno_origins detroit_berlin_techno_heritage; do
  python "make_${name}.py"
done
python make_ibiza_history.py
python make_portugal_rave_decade.py
python make_new_york_dance_clubs.py
python make_san_francisco_dance_floor.py
for svg in *.svg; do
  rsvg-convert -w 1600 -h 900 "$svg" -o "${svg%.svg}.png"
done
```

The SVG files are intermediate and are not committed.

In `ibiza-history.png` the sun's reflection on the sea is drawn as 26 strokes, one per year from 2000 at the horizon to 2025 nearest the viewer, each as long as that year's passenger count at Ibiza airport as printed by the [`ibiza-history`](../../ibiza-history) companion (Aena). The two dim strokes near the bottom are 2020 and 2021.

In `portugal-rave-decade.png` the light rising from the castle courtyard is drawn as 66 beams, one per year from 1960 on the far left to 2025 on the far right, each as long as Portugal's population aged 20-29 on 1 January of that year (Eurostat `demo_pjangroup`, as read by the [`portugal-rave-decade`](../../portugal-rave-decade) companion). The nine warm beams are the rave decade, 1993-2001, near the 2001 peak of 1,596,684. The beams from 2022 are dashed because Eurostat flags a break in series that year.

In `new-york-dance-clubs.png` Manhattan's West Side street grid is laid on its side, streets running left to right from below Houston Street to 50th Street and avenues stacking from the Hudson at the top to Third Avenue at the bottom. Each glowing point is a venue in the [`new-york-dance-clubs`](../../new-york-dance-clubs) companion at its approximate block, with an area that grows with the years it was open, orange for megaclubs and blue for DJ clubs (the ring at West 27th Street is the Sound Factory around Twilo, which shared the building). The gold dotted path joins the addresses Shelter moved between, from Tribeca to West 39th Street.

In `san-francisco-dance-floor.png` a temporary city on the playa is seen at a low angle as concentric open rings around a small fire, the plan of Black Rock City, open towards a full moon rising through fog. Each ring is one year of Burning Man from 1986 (innermost) to 2025 (outermost), with a radius that grows with the square root of that year's population as read by the [`san-francisco-dance-floor`](../../san-francisco-dance-floor) companion, so the area inside each ring follows the size of the crowd. The four blue rings are the Baker Beach years in San Francisco (1986-1989), the gold rings the desert, and the two dashed rings 2020 and 2021, when there was no regular event.
