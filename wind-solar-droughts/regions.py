"""Region names and approximate centres for the European countries.

US regions get capacity-weighted centres from the plant list (``us_regions.csv``). European countries get
the approximate geographic centre of the country's mainland, rounded to a tenth of a degree; they are used
only for distances between countries, where an error of tens of kilometres does not matter.
"""

from __future__ import annotations

EU_CENTRES: dict[str, tuple[str, float, float]] = {
    # code: (name, lat, lon)
    "AT": ("Austria", 47.6, 14.1),
    "BE": ("Belgium", 50.6, 4.6),
    "BG": ("Bulgaria", 42.7, 25.3),
    "CH": ("Switzerland", 46.8, 8.2),
    "CZ": ("Czechia", 49.8, 15.5),
    "DE": ("Germany", 51.2, 10.4),
    "DK": ("Denmark", 56.0, 9.3),
    "EE": ("Estonia", 58.6, 25.0),
    "ES": ("Spain", 40.2, -3.6),
    "FI": ("Finland", 64.0, 26.0),
    "FR": ("France", 46.6, 2.4),
    "GR": ("Greece", 39.1, 22.0),
    "HR": ("Croatia", 45.1, 15.6),
    "HU": ("Hungary", 47.2, 19.4),
    "IE": ("Ireland", 53.2, -8.1),
    "IT": ("Italy", 42.8, 12.6),
    "LT": ("Lithuania", 55.3, 23.9),
    "LU": ("Luxembourg", 49.8, 6.1),
    "LV": ("Latvia", 56.9, 24.6),
    "NL": ("Netherlands", 52.2, 5.5),
    "NO": ("Norway", 61.4, 9.0),
    "PL": ("Poland", 52.1, 19.4),
    "PT": ("Portugal", 39.6, -8.0),
    "RO": ("Romania", 45.9, 24.9),
    "SE": ("Sweden", 62.2, 15.6),
    "SI": ("Slovenia", 46.1, 14.8),
    "SK": ("Slovakia", 48.7, 19.7),
    "UK": ("United Kingdom", 53.9, -2.2),
    "ME": ("Montenegro", 42.8, 19.3),
    "RS": ("Serbia", 44.0, 20.9),
    "BA": ("Bosnia and Herzegovina", 44.2, 17.8),
    "MK": ("North Macedonia", 41.6, 21.7),
    "AL": ("Albania", 41.1, 20.0),
    "GB": ("United Kingdom", 53.9, -2.2),
}
EU_BY_NAME = {name.lower(): code for code, (name, _, _) in EU_CENTRES.items() if code != "GB"}
EU_BY_NAME.update(
    {
        "czech republic": "CZ",
        "great britain": "UK",
        "uk": "UK",
        "the netherlands": "NL",
        "macedonia": "MK",
        "republic of macedonia": "MK",
        "bosnia": "BA",
    }
)

US_NAMES = {
    "CAL": "California",
    "CAR": "Carolinas",
    "CENT": "Central",
    "FLA": "Florida",
    "MIDA": "Mid-Atlantic",
    "MIDW": "Midwest",
    "NE": "New England",
    "NY": "New York",
    "NW": "Northwest",
    "SE": "Southeast",
    "SW": "Southwest",
    "TEN": "Tennessee",
    "TEX": "Texas",
    "US48": "Contiguous US",
}


def eu_code(label: str) -> str | None:
    """ISO code for a country label in the Reading files (a code or a name)."""
    s = str(label).strip()
    if s.upper() in EU_CENTRES:
        return "UK" if s.upper() == "GB" else s.upper()
    return EU_BY_NAME.get(s.lower())
