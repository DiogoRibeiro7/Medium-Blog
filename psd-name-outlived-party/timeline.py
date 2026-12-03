"""Dated facts about the PPD/PSD used in the timeline figure.

Every entry carries the public source it was checked against. Dates are given
as decimal years for plotting; where only the year is documented the entry
says so. These are documentary records, not a dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Final


@dataclass(frozen=True)
class Span:
    """A period on one lane of the timeline."""

    lane: str
    start: float
    end: float
    label: str
    source: str


@dataclass(frozen=True)
class Event:
    """A dated point on one lane of the timeline."""

    lane: str
    when: float
    label: str
    source: str


def ym(year: int, month: int) -> float:
    """Decimal year at the middle of a month."""
    if not 1 <= month <= 12:
        raise ValueError(f"Invalid month {month}")
    return year + (month - 0.5) / 12


NOW: Final[float] = ym(2026, 12)
WIKI_PSD: Final[str] = "https://en.wikipedia.org/wiki/Social_Democratic_Party_(Portugal)"

LANES: Final[tuple[str, ...]] = ("Party", "International family", "In government")

SPANS: Final[tuple[Span, ...]] = (
    Span("Party", ym(1974, 5), 1976.5, "PPD", WIKI_PSD),
    # The registry of the name change is documented to the year only.
    Span("Party", 1976.5, NOW, "PSD (from 1976)", WIKI_PSD),
    Span(
        "International family",
        ym(1985, 6),
        ym(1996, 11),
        "Liberal International",
        "https://en.wikipedia.org/wiki/Liberalism_in_Portugal",
    ),
    Span(
        "International family",
        ym(1996, 11),
        NOW,
        "European People's Party",
        "https://www.janusonline.pt/arquivo/docs1998/artigo_janus98_3_7.doc",
    ),
    Span(
        "In government",
        ym(1974, 5),
        ym(1976, 7),
        "provisional govts\nwith PS, PCP",
        "https://www.cvce.eu/obj/portuguese_provisional_governments_1974_1976-en-86350110-d526-4300-bd0e-100b908e65fe.html",
    ),
    Span(
        "In government",
        ym(1980, 1),
        ym(1983, 6),
        "AD: with\nCDS, PPM",
        "https://en.wikipedia.org/wiki/VI_Constitutional_Government_of_Portugal",
    ),
    Span(
        "In government",
        ym(1983, 6),
        ym(1985, 11),
        "with PS",
        "https://en.wikipedia.org/wiki/IX_Constitutional_Government_of_Portugal",
    ),
    Span(
        "In government",
        ym(1985, 11),
        ym(1995, 10),
        "alone (Cavaco Silva)",
        "https://en.wikipedia.org/wiki/Cavaco_Silva%27s_Cabinets_(1985%E2%80%931995)",
    ),
    Span("In government", ym(2002, 4), ym(2005, 3), "with CDS", WIKI_PSD),
    Span("In government", ym(2011, 6), ym(2015, 11), "with CDS", "https://en.wikipedia.org/wiki/Pedro_Passos_Coelho"),
    Span(
        "In government",
        ym(2024, 4),
        NOW,
        "AD: with CDS",
        "https://en.wikipedia.org/wiki/2025_Portuguese_legislative_election",
    ),
)

MILESTONES: Final[tuple[Event, ...]] = (
    Event("International family", 1975.5, "1975: bid for the Socialist International, vetoed by PS", WIKI_PSD),
    Event(
        "Party",
        ym(1976, 4),
        "1976: votes for the Constitution",
        "https://observador.pt/explicadores/ha-um-problema-com-a-nossa-constituicao/",
    ),
    Event(
        "Party",
        ym(1979, 4),
        "1979: 37 MPs leave (later ASDI)",
        "https://observador.pt/opiniao/40-anos-depois-da-asdi-a-mesma-pergunta/",
    ),
    Event(
        "Party",
        ym(2020, 11),
        "2020: Azores regional deal with Chega",
        "https://rr.pt/noticia/politica/2020/11/07/presidente-indigitado-dos-acores-compromete-se-com-novo-paradigma-de-governacao/214011/",
    ),
)

# Second panel: the last legislature, issue by issue.
RECENT_LANES: Final[tuple[str, ...]] = (
    "With Chega",
    "Without Chega",
    "Leadership line",
)
RECENT: Final[tuple[Event, ...]] = (
    Event(
        RECENT_LANES[2], ym(2023, 9), '"não é não"', "https://www.dn.pt/101728245/o-nao-e-nao-era-afinal-so-sensacao/"
    ),
    Event(
        RECENT_LANES[0],
        ym(2025, 7),
        "foreigners law",
        "https://www.rtp.pt/noticias/politica/presidente-da-republica-envia-lei-dos-estrangeiros-para-o-tribunal-constitucional_n1671514",
    ),
    Event(
        RECENT_LANES[0],
        ym(2025, 11),
        "local executive\n(Sintra)",
        "https://rr.pt/noticia/politica/2025/11/07/acordo-com-chega-marco-almeida-diz-que-nao-ha-votos-de-primeira-e-de-segunda/446955/",
    ),
    Event(
        RECENT_LANES[2],
        ym(2026, 1),
        "no endorsement in\nSeguro v. Ventura",
        "https://eco.sapo.pt/2026/01/18/montenegro-nao-escolhe-entre-seguro-e-ventura-para-belem-espaco-do-psd-nao-estara-representado/",
    ),
    Event(
        RECENT_LANES[0],
        ym(2026, 4),
        "nationality law",
        "https://www.idealista.pt/news/financas/economia/2026/04/02/74764-lei-da-nacionalidade-aprovada-com-votos-de-psd-chega-cds-e-il",
    ),
    Event(
        RECENT_LANES[2],
        ym(2026, 5),
        '"não é não" kept\nfor government',
        "https://eco.sapo.pt/2026/05/18/montenegro-diz-que-vai-manter-nao-e-nao-ao-chega-mas-tambem-ao-bloco-central-com-ps/",
    ),
    Event(
        RECENT_LANES[0],
        ym(2026, 6),
        "social benefit,\nrevision timetable",
        "https://rr.pt/noticia/politica/2026/06/02/psd-e-chega-acordam-entrega-de-projetos-de-revisao-constitucional-ate-20-de-dezembro/473015/",
    ),
    Event(
        RECENT_LANES[1],
        ym(2026, 6),
        "labour reform\ndefeated",
        "https://eco.sapo.pt/2026/06/19/chega-tira-o-tapete-ao-governo-e-rejeita-reforma-da-lei-do-trabalho-no-parlamento/",
    ),
    Event(
        RECENT_LANES[0],
        ym(2026, 9),
        "rental law",
        "https://observador.pt/2026/09/30/arrendamento-psd-e-chega-assinam-acordo-para-alterar-proposta-do-governo-na-especialidade/",
    ),
    Event(
        RECENT_LANES[2],
        ym(2026, 10),
        "rejects a pact\nwith Chega and IL",
        "https://www.sabado.pt/portugal/amp/montenegro-responde-a-passos-psd-nao-ganha-em-estar-acorrentado-ao-chega",
    ),
    Event(
        RECENT_LANES[1],
        ym(2026, 11),
        "2027 budget\n(PS abstains)",
        "https://www.forbespt.com/oe2027-votacao-final-global-confirma-aprovacao-bruxelas-alerta-para-aumento-da-despesa-acima-do-recomendado/",
    ),
)


def validate() -> None:
    """Fail on impossible spans, unknown lanes, overlaps or missing sources."""
    for span in SPANS:
        if span.lane not in LANES or not span.start < span.end <= NOW:
            raise ValueError(f"Invalid span {span}")
    for lane in LANES:
        ordered = sorted((s for s in SPANS if s.lane == lane), key=lambda s: s.start)
        for left, right in pairwise(ordered):
            if right.start < left.end:
                raise ValueError(f"Overlapping spans on {lane}: {left.label} / {right.label}")
    for event in MILESTONES:
        if event.lane not in LANES or not 1974 <= event.when <= NOW:
            raise ValueError(f"Invalid milestone {event}")
    for event in RECENT:
        if event.lane not in RECENT_LANES or not 2023 <= event.when <= NOW:
            raise ValueError(f"Invalid recent event {event}")
    for item in (*SPANS, *MILESTONES, *RECENT):
        if not item.source.startswith("https://"):
            raise ValueError(f"Missing source for {item}")
