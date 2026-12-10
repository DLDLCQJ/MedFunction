# GitHub release preparation

Publish the contents of `MedFunction/` as a standalone repository. The surrounding workspace contains raw infant recordings, cohort tables, experimental outputs and unrelated repositories; do not stage the workspace wholesale.

## Source archive

```bash
python tools/build_release.py
```

The archive includes only the source/configuration/documentation allowlist and an explicit aggregate artifact-ceiling JSON. It excludes caches, real `.env` files, recordings, models, cohort tables, generated reports, downloaded literature and retrieval indexes. Inspect the archive contents before uploading; `.gitignore` alone does not remove files already tracked by Git.

## Author decisions before publication

- Select a license that the authors/institution are authorized to grant; add the actual LICENSE file. No license was chosen on the authors' behalf.
- Add approved author names, repository URL, manuscript citation/DOI and artifact distribution terms when available.
- Confirm permission and provenance for the aggregate reference values and QC ceilings. The archive contains these inherited values but no individual participant rows.
- Record the tested V176 source revision and checkpoint hashes for any separately distributed neural model. No upstream source or weights are bundled in this standalone release.
- Complete independent validation before describing the application as clinically predictive. Do not publish illustrative scores or internal CV as established clinical accuracy.

## Operational scope

The default is a local research app with no authentication. Use localhost and de-identified research inputs. A shared service requires access control, TLS, request/resource limits, retention policies, and explicit approval of external processors. The code has not implemented those deployment services.

Uploads are bounded and processed in memory after the framework's multipart handling (which may use temporary files). Reports and chat context remain in process memory until reset/expiry/eviction/restart. Avoid sensitive filenames; output filenames and metadata appear in the report/API response. When `LLM_ENABLED=true`, prompts include report findings/context and are sent to `LLM_BASE_URL`. PubMed retrieval is a separate, explicit command.

## Changes in this preparation

- Offline standalone defaults, optional heavy retrieval/LLM dependencies and CPU Docker startup.
- Strict input/count/rate/shape validation, disabled NumPy pickle loading, bounded archives and no automatic QC bypass/reintroduction of rejected epochs.
- Checkpoint pairing, failure visibility and upstream PSD mean restoration.
- Complete-ensemble outer-fold evaluation, nested tuning for calibration, fixed weights, subject-ID checks and prospective feature exclusion.
- Illustrative scores separated from probabilities, corrected logistic-member attributions and descriptive uncertainty labels.
- Required per-session identifiers, bounded/expiring memory, new-report chat reset, request validation and nonblocking API inference.
- Synthetic tests, CI and an allowlisted release builder.
