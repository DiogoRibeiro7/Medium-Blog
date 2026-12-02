# Research data reuse policy

These instructions apply to new research and changes to existing research. Preserve
existing published results, exact historical snapshots, and pinned companion links.
Do not silently migrate a completed study to a newer data vintage.

## Shared platform

- Source discovery, approved immutable snapshots, source licensing and provenance:
  [data registry](https://github.com/DiogoRibeiro7/data).
- Shared ingestion, curation, versioned analytical catalogue, private R2 archive and
  accepted Neon serving: [data-platform-lab](https://github.com/DiogoRibeiro7/data-platform-lab).
- Read the platform's [research data reuse guide](https://github.com/DiogoRibeiro7/data-platform-lab/blob/main/docs/research-data-reuse.md)
  before acquiring data. If a new platform feature is not merged or deployed yet,
  do not invent its availability or a successful hosted execution.

## Required order of operations

1. Define the research question, target population/geography, time range, grain,
   price basis, units and required variables before acquiring anything.
2. Search the canonical registry and, where available, the shared analytical
   catalogue (`data-platform-lab research-data search --backend r2 --query "…"`).
   Inspect actual catalogue metadata and verified data, not just a model definition
   or an unimplemented source proposal. If R2 is unavailable, inspect the verified
   local catalogue/cache and the canonical registry.
3. Reuse an existing semantically compatible exact vintage. A newer release, an
   additional coverage period or different unit is a justified acquisition only
   when required by the study; record the reason. Never re-download an identical
   canonical snapshot merely because the article is new.
4. For archived analytical data, commit an `article-data.json` in the analysis
   folder using the platform's [v1 schema](https://github.com/DiogoRibeiro7/data-platform-lab/blob/main/schemas/article-data-v1.schema.json).
   Pin each dependency alias, namespaced dataset ID, complete catalogue SHA-256,
   Parquet SHA-256 and selected columns. Select real hashes returned by discovery;
   placeholders, floating branches and implicit latest are not valid inputs.
   Use `research-data resolve --contract article-data.json --backend r2` to populate
   the verified local cache and `--backend offline` for repeated runs. Retain the
   resolved source pins, attribution, model/SQL and file fingerprints alongside
   analytical outputs. Column lists describe intended use, not access control.
5. For canonical data not yet curated, reuse the registry's exact commit, canonical
   path and SHA-256 contract. Use its existing fetch/handoff machinery; preserve
   original licensing and attribution. Record genuinely missing data in the
   registry using its review/acquisition conventions, and implement reusable
   curation in data-platform-lab when appropriate. Register implemented canonical
   consumers centrally only after tests pass.
6. Prefer verified local Parquet/DuckDB for repeated analysis and cross-study
   joins; use Neon only for accepted, explicitly pinned read-only queries. Check
   units, missingness, geographic codes and join cardinality; never impute or mix
   price bases silently. Do not query entire warehouse tables repeatedly just to
   filter them locally. Respect free-tier budgets and cache verified inputs.
7. Keep provider credentials in private environment/configuration, never in code,
   article contracts, generated results, commits or logs. Do not deploy hosted
   data, provision production resources, modify database privileges or expose an
   API publicly without explicit operator authorization. A local CI proof is
   not a cloud deployment.
8. Keep independent tests and a reproducible offline or canonical-data path.
   Ordinary unit tests use deterministic fixtures and require no hosted
   credentials. Preserve data/evidence and do not rewrite historical outputs
   unless an explicit reviewed scientific revision calls for it.

Use typed, documented code and explicit validations. Do not report a proposed
model, inaccessible source, failed pipeline or unverified vintage as a result.

## Research companion conventions

Read the repository README and the article folder README. Each analysis folder
has its own environment; do not introduce a mandatory repository-wide
environment or replace existing pinned source contracts mechanically. Put
article-specific statistics, tests, results and figures here; reusable source
ingestion and generic curation belong in the platform. Record exact input pins
and evidence in the analysis folder and reference them from its README.
Preserve existing paths, generated project indexes and public/private editorial
separation. Follow the established merge-commit requirement and use pull requests;
do not merge changes yourself. Do not commit full manuscripts or credentials.
