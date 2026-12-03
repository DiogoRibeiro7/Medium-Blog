# Passing networks across the FC Porto v Benfica Clássicos, 2025-2026

Companion code for a Medium article that reads team cohesion ("chemistry") from event data across the Clássicos of
Francesco Farioli's time at FC Porto. Porto's coach is the same in every match, while Benfica changes from José Mourinho
to Marco Silva:

- 5 Oct 2025, Liga, Estádio do Dragão: 0-0
- 14 Jan 2026, Taça de Portugal quarter-final, Estádio do Dragão: 1-0
- 8 Mar 2026, Liga, Estádio da Luz: 2-2
- 20 Sep 2026, Liga, Estádio do Dragão: 3-1, Benfica down to ten from the 35th minute

Only event data is used (passes, receptions, shots, with pitch coordinates). There is no public tracking data for these
matches, so off-ball movement is out of reach and every claim about cohesion is a claim about passes.

## Data (`fetch_classicos.py`, `data/`, not tracked)

The events are WhoScored's match-centre data (Opta). Their licence does not allow storing or redistributing them, so
the files stay in `data/` on the machine that fetched them and are never committed or uploaded as a public artifact.

`fetch_classicos.py` reads the exact names of the Portuguese competitions from WhoScored, registers them with
[soccerdata](https://github.com/probberechts/soccerdata), finds every Porto v Benfica match already played in the
requested seasons and saves its full match-centre JSON, a `manifest.json` and a zip of both. A match missing from the
fixture lists can be fetched by URL with `--url`.

WhoScored checks visitors for bots, so the script drives a real Chrome window and needs a home connection. A
GitHub-hosted runner does not get through: on 3 December 2026 the manual workflow `classico-pass-networks-fetch-probe.yml`
was answered with a CAPTCHA and received no data. The workflow fetches into the runner's temp folder and keeps nothing,
so it can be rerun safely if WhoScored changes its check.

## Run

```
pip install -r requirements.txt
python -m unittest discover -s tests -v
python fetch_classicos.py --list-only    # the matches it would download
python fetch_classicos.py                # writes data/classico_whoscored_events.zip
```

Requires Google Chrome and Python 3.10-3.14.

Contact: dfr@esmad.ipp.pt
