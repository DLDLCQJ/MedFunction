# Validation record — 9 December 2026

This records software verification during GitHub preparation, not a clinical validation study.

| Check | Result |
|---|---|
| Synthetic regression and end-to-end suite | 28 passed |
| Extracted standalone source archive, outside the research workspace | 28 passed; no sibling EEG source/data required |
| Real V176 codec + conditional diffusion checkpoints on synthetic signals | Passed CPU inference, 3 tones, 8 draws / 8 steps |
| Feature parity against active `codes/EEG/utils/language_prediction.py` | All 18 values matched at `rtol=atol=1e-12` for three synthetic tones |
| Full, unmodified Logistic/RF/SVM hyperparameter grids | Passed nested training, bundle export/reload and inference on 24 synthetic rows; 3 outer folds, 1 repeat, 2 inner folds |
| Browser dashboard | Synthetic analysis, score cards, figures, report and local chat verified; no browser console errors |
| Python compilation / JavaScript syntax | Passed |
| Release ZIP integrity and excluded file types | Passed; source plus SHA-256 manifest; no individual recordings, cohort tables or model weights |

Local verification used Python 3.9.0, NumPy 1.26.4, SciPy 1.13.0, scikit-learn 1.4.2, pandas 2.2.2, PyTorch 2.2.2, FastAPI 0.128.8 and Pydantic 2.11.10. This existing local interpreter was used in an isolated temporary environment for additional API test dependencies. New installations should use the documented Python 3.10/3.11 setup; the GitHub Actions matrix targets those versions, but remote CI has not run because the code has not been published.

Docker is not installed in the verification environment, so the container build was not executed. Live hosted LLM calls, optional dense embeddings, PubMed network retrieval and CUDA/MPS neural inference were not exercised. The browser demo uses signal processing, regardless of the device reported by auto-detection. No participant outcome model was fitted, no real infant recording was uploaded, and no performance estimate from synthetic data is a research result.

The active V176 source/checkpoints remain external to the standalone release. Snapshot, license and distribute approved upstream source/model artifacts separately if needed for reproducibility. Publication still requires the authors' license choice and provenance/release approval for inherited aggregate reference values.
