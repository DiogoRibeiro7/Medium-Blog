"""Read the pinned inputs into tidy tables.

Two inputs, both fetched and checked by ``fetch.py``:

* Epoch AI's price and benchmark panel from the repository ``epoch-research/llm-benchmark-efficiency``
  at a fixed commit (``data/epoch``). Two CSV files with one row per model and price: the release date
  (or, for some rows, the date a price was observed), the blended price in US dollars per million
  tokens, and benchmark scores. Epoch's own notebook concatenates the two files, and so does this one.
* The anchor tables of the data registry dataset ``frontier-model-price-anchors-2026-12-08``
  (``data/anchors``): Artificial Analysis scores and costs for Google's 2025-2026 models and a few
  peers, and scalar figures (Alphabet's capital expenditure, DeepSeek-V3's training run, Epoch's
  trend rates) with a source per row.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EPOCH_FILES = ("aa_data_with_math5.csv", "epoch_ai_price_data_not_in_aa_with_benchmarks.csv")

# Benchmarks with an absolute scale (percent correct). HumanEval is left out because the panel holds
# implausible values for two models (Llama-3-Instruct-70B at 18, Gemini-1.5-Flash-8B at 12), and the
# Chatbot Arena Elo is relative: the same Elo means different things at different dates.
BENCHMARKS = ("MMLU", "GPQA Diamond", "MATH-500", "MATH 5")

# Developer of each model, by the start of its name in the panel.
ORG_PREFIXES: tuple[tuple[str, str], ...] = (
    ("GPT", "OpenAI"),
    ("o1", "OpenAI"),
    ("o3", "OpenAI"),
    ("Claude", "Anthropic"),
    ("Gemini", "Google"),
    ("Gemma", "Google"),
    ("Llama", "Meta"),
    ("Mistral", "Mistral AI"),
    ("Phi", "Microsoft"),
    ("DeepSeek", "DeepSeek"),
    ("Cohere", "Cohere"),
    ("Command", "Cohere"),
    ("Jamba", "AI21 Labs"),
    ("Reka", "Reka AI"),
)

# Models whose weights were published; their prices are set by third-party hosts competing to serve
# them, not by the developer.
OPEN_WEIGHT_PREFIXES = ("Llama", "Mistral", "Gemma", "Phi", "DeepSeek")
OPEN_WEIGHT_EXCEPTIONS = ("Mistral-Large-2024-02", "Mistral-Small-2024-02")


# Rows of the second Epoch file whose date is when a price was recorded, later than the model's public
# release (Epoch's notebook treats every date as a date of availability). With the true, earlier date a
# follower could have arrived sooner, and a model could even have changed which record stood, so the
# direction of the error is not fixed. The check in analysis.py drops the rows: an exclusion sensitivity
# analysis, not a bound on the dating error, because the panel can also miss earlier qualifying offers.
LATE_DATED_ROWS: frozenset[tuple[str, str]] = frozenset(
    {
        ("GPT-3 175B (davinci)", "2022-08-31"),  # GPT-3 was in the API from 2020
        ("GPT-3 175B (davinci)", "2024-01-04"),  # this row's score is davinci-002, released August 2023
        ("Llama 2-7B", "2023-12-01"),  # Llama 2 was released in July 2023
        ("Llama 2-70B Chat", "2023-12-01"),
        ("Llama 2-13B", "2023-12-08"),
        ("Llama 2-7B", "2024-04-14"),
        ("Llama 2-13B", "2024-04-14"),
        ("Claude 2", "2024-08-12"),  # July 2023
        ("Claude 2.1", "2024-08-12"),  # November 2023
        ("Claude Instant", "2024-08-12"),  # March 2023
        ("Gemini 1.0 Pro", "2024-08-12"),  # December 2023
        ("Cohere Command", "2024-08-13"),  # 2023
        ("Cohere Command Light", "2024-08-13"),  # 2023
        ("Command R", "2024-08-13"),  # March 2024
        ("Command R+", "2024-08-13"),  # April 2024
        ("Command R+", "2024-09-13"),  # the August 2024 update, released on 30 August
        ("DeepSeek-Coder-V2 236B", "2024-09-11"),  # June 2024
        ("Jamba 1.5-Large", "2024-09-12"),  # August 2024
        ("Reka Core", "2024-09-14"),  # April 2024
        ("Mistral 7B", "2024-09-14"),  # September 2023
    }
)


# Public release of each benchmark (first arXiv version). Scores in the panel were measured after the
# fact, so a record dated before its benchmark existed could not have been observed when it was set:
# GPQA (Diamond is one of its subsets) appeared after the March and November 2023 GPT-4 records.
BENCHMARK_RELEASED: dict[str, pd.Timestamp] = {
    "MMLU": pd.Timestamp("2020-09-07"),  # Hendrycks et al., arXiv:2009.03300
    "GPQA Diamond": pd.Timestamp("2023-11-20"),  # Rein et al., arXiv:2311.12022
    "MATH-500": pd.Timestamp("2023-05-31"),  # Lightman et al., Let's Verify Step by Step, arXiv:2305.20050
    "MATH 5": pd.Timestamp("2021-03-05"),  # Hendrycks et al., the MATH dataset, arXiv:2103.03874
}


def organization(model: str) -> str:
    """Developer of a model from its name; raises if the name matches no known prefix."""
    for prefix, org in ORG_PREFIXES:
        if model.startswith(prefix):
            return org
    raise ValueError(f"no organization for model {model!r}")


def open_weight(model: str) -> bool:
    """True when the model's weights were public, so its price is a hosting price."""
    return model.startswith(OPEN_WEIGHT_PREFIXES) and model not in OPEN_WEIGHT_EXCEPTIONS


def epoch_panel(folder: Path | None = None) -> pd.DataFrame:
    """The two Epoch files as one table: model, organization, date, price and the four benchmarks.

    Rows without a price are dropped, as in Epoch's notebook. A model can appear more than once, with
    different prices at different dates (price cuts); each row means "this score could be bought at
    this price from this date".
    """
    folder = folder or DATA / "epoch"
    parts = []
    for name in EPOCH_FILES:
        part = pd.read_csv(folder / name)
        part["file"] = name
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame(
        {
            "model": raw["Model Name"].str.strip(),
            "date": pd.to_datetime(raw["Release Date"].str.strip(), format="%Y-%m-%d"),
            "price": raw["USD per 1M Tokens"].astype(float),
            "file": raw["file"],
        }
    )
    for b in BENCHMARKS:
        out[b] = raw[b].astype(float)
    out = out.dropna(subset=["price"])
    out = out[out["price"] > 0]
    out["organization"] = out["model"].map(organization)
    out["open_weight"] = out["model"].map(open_weight)
    keys = set(zip(out["model"], out["date"].dt.strftime("%Y-%m-%d"), strict=True))
    missing = LATE_DATED_ROWS - keys
    if missing:
        raise ValueError(f"late-dated rows not in the panel: {sorted(missing)}")
    out["late_dated"] = [(m, d) in LATE_DATED_ROWS for m, d in zip(out["model"], out["date"].dt.strftime("%Y-%m-%d"), strict=True)]
    out = out.drop_duplicates(subset=["model", "date", "price"]).sort_values(["date", "price", "model"]).reset_index(drop=True)
    return out


def model_observations(folder: Path | None = None) -> pd.DataFrame:
    """Artificial Analysis scores and costs, one row per model, index date and setting."""
    folder = folder or DATA / "anchors"
    m = pd.read_csv(folder / "model_observations.csv", parse_dates=["release_date", "index_as_of"])
    return m


def anchors(folder: Path | None = None) -> dict[str, float]:
    """Scalar anchors by id (Alphabet capex, DeepSeek-V3, Epoch trend rates, coding-agent costs)."""
    folder = folder or DATA / "anchors"
    a = pd.read_csv(folder / "anchors.csv")
    if a["anchor_id"].duplicated().any():
        raise ValueError("duplicate anchor ids")
    return dict(zip(a["anchor_id"], a["value"].astype(float), strict=True))
