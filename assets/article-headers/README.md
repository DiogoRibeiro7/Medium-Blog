# Article header images

Original header illustrations for essays published on Medium. Each image is drawn by a small Python script that writes an SVG, which is then rendered to a 1600×900 PNG. No photographs, no real people and no logos are used.

| Image | Article | Script |
|---|---|---|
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
for svg in *.svg; do
  rsvg-convert -w 1600 -h 900 "$svg" -o "${svg%.svg}.png"
done
```

The SVG files are intermediate and are not committed.
