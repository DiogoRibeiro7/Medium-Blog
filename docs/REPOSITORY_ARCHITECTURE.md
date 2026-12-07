# Repository architecture and maintenance

## Ownership and public contract

Medium-Blog is the public computational companion to articles, experiments and technical notes. It is an archive of independent projects, not a single Python application.

- This repository owns research code, notebooks, data permitted for public distribution, provenance, figures, results and independent scientific tests.
- The private [editorial repository](https://github.com/DiogoRibeiro7/research-articles-medium) owns long-form manuscripts, article numbering and publication status.
- Shared datasets and versioned data contracts follow the [shared research data guide](shared-research-data.md).
- [`projects.yml`](../projects.yml) is the source of truth for grouping public project folders. [`scripts/build_readme.py`](../scripts/build_readme.py) generates the Projects section of [README.md](../README.md) from it and project README headings. Do not maintain a second index or edit the generated section by hand.

Published paths are public interfaces. Preserve historical folder names, notebooks, figures, pinned commits and companion release tags. Do not rewrite history or move old material merely to normalize names. Existing article-path notices remain for compatibility; they are not public manuscripts.

## Project boundaries

New study folders use descriptive lowercase, hyphen-separated names. Each maintained project owns its dependency definitions and execution instructions. A README should identify the research question, data sources and licensing, how to reproduce results, and which outputs support the published claims.

Add a project to `projects.yml`, with its series part if applicable. Unlisted folders appear under "Not yet sorted" rather than disappearing from the catalogue. Keep dependencies local; a root-level Python environment or automated repository-wide package upgrades are inappropriate for this archive.

The [Blood_Pressure_Missingness](../Blood_Pressure_Missingness/) project is a reference for engineering and privacy discipline, not a mandatory template for small demonstrations. Choose the engineering depth according to scientific and operational risk.

## Automation

Project workflows install only the project's environment, use path filters where practical and protect its numerical and scientific invariants. Repository-level automation checks structure and hygiene, not execution of every historical notebook.

- [readme-index](../.github/workflows/readme-index.yml) validates the project configuration on pull requests and regenerates the catalogue after merges.
- [Repository artifact hygiene](../.github/workflows/repository-artifact-hygiene.yml) rejects known disposable tracked files and prevents full editorial manuscripts from reappearing in public.
- [Companion tagging](../.github/workflows/tag-companions.yml) versions changed companion folders so published outputs can link to immutable versions.

Dependency updates are project-local maintenance decisions. The former repository-wide Dependabot version update configuration was removed; repository security settings are a separate matter.

## Maintenance and reproducibility

Catalogue groups describe topics and series; they do not certify reproducibility. Use the following tiers only after a project-specific assessment:

| Tier | Meaning |
| --- | --- |
| A — Maintained | Documented environment and execution path, appropriate validation and active maintenance. |
| B — Reproducible archive | Main results reproducible in a documented environment; no promise of continuous updates. |
| C — Reference archive | Preserved for provenance or historical value; execution may require obsolete dependencies or unavailable data. |
| D — Unclassified | Not yet audited; no reproducibility claim. |

Do not infer a tier from a folder name or the age of a project. Document verified status, source vintages, dependencies, original publication links, attribution and audit date in project documentation as each project is reviewed. Preserve historical results rather than silently rerunning them against newer data or altering scientific conclusions.

## Data and artifacts

Keep private, restricted or secret-backed source data outside the public tree. Retain the public data licences, source pins, attribution, reproducible evidence, publication figures and results required to support claims. Commit derived outputs when required for reproducibility or stable publication links; keep caches, temporary exports and other disposable artifacts out of Git. Avoid large unnecessary generated files in new work, but do not assume a historical binary or notebook output is disposable.

## Legacy audit and cleanup

The landing page, structured project catalogue and lightweight hygiene automation are implemented. The remaining work is incremental: classify historical root artifacts and projects, assess reproducibility, and record publication/provenance metadata where verified. A full historical execution audit is not a prerequisite for maintaining new studies.

For each proposed removal or move:

1. Inspect content and provenance; determine whether it is source, published evidence, tooling, a duplicate or a disposable artifact.
2. Search internal references, inspect Git history and check likely external publication links where practical.
3. Preserve unique research material and stable public paths when ownership or external usage remains uncertain.
4. Keep cleanup in reviewable pull requests, separate from scientific revisions. Document why removed material is redundant or obsolete and retain recoverability in Git history.

Prioritize high-value or frequently reused projects for reproducibility audits. Leave unaudited historical projects intact rather than classifying them as garbage on appearance alone. The goal is a legible public archive with a single project catalogue, explicit project boundaries and trustworthy research evidence.
