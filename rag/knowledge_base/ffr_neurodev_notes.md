# MedFunction project notes — not a clinical evidence review

These notes describe software behavior and limitations. They are not peer-reviewed evidence, diagnostic criteria, normative cutoffs or care recommendations. The application must not treat its own documentation as external validation.

## 1. Recording contract
The research protocol uses G2=98 Hz, G3=196 Hz and G4=392 Hz tones, 20 kHz sampling and 6400-sample epochs starting at −50 ms. Amplitude units must match the training acquisition. Invalid lengths, nonfinite values and incompatible sampling rates are rejected.

## 2. Source-only denoising
V176 uses a physiological codec and conditional latent diffusion with same-acquisition sibling tone context. Source A averages and split-half noise evidence come only from observed epochs. The virtual complement is a model estimate, not additional measured data. The standalone signal-prior fallback is a demonstration, not the trained V176 model.

## 3. Features and language outcomes
Eighteen temporal and spectral features summarize the projected waveform. A supervised language model needs a prespecified labeled outcome, participant-disjoint evaluation and appropriate acquisition compatibility. A cohort-relative percentile is not automatically a normative developmental threshold. No clinical accuracy is established by the shipped software.

## 4. Cognition, memory and communication
These optional research domain heads require their own supervised labels and validation. Placeholder Bayley_Memory and Bayley_Communication column names do not establish standardized assessment scales. Without trained heads, the cards use illustrative, hand-selected formulas. These scores cannot establish an infant's developmental ability, delay or risk.

## 5. Prediction and attribution boundaries
Cohort-fitted probabilities require external discrimination and calibration assessment. Distance from a decision threshold is not confidence. The descriptive average across domain scores is not a combined risk probability. Attributions describe the logistic member's standardized log-odds or a demo formula; pathway groupings are annotations, not causal anatomy.

## 6. Quality and uncertainty
Global artifact ceilings and local MAD filters are applied to the source acquisition. If QC leaves fewer than two usable epochs, processing stops. Pre-averaged data use a baseline proxy and trigger a warning. Draw standard deviation does not establish 95% coverage, and signal-prior spread is a heuristic noise scale. Higher SNR does not by itself prove physiological fidelity.

## 7. Longitudinal evaluation
New models exclude DiffAge, the future EEG-to-assessment interval. Participants with repeated visits must be aggregated or handled in an explicit grouped study before training. Upstream denoiser exposure can invalidate otherwise nested downstream cross-validation. Six participants per class is a software constraint, not a sufficient validation sample.

## 8. Reports and retrieved text
Reports are research outputs and do not recommend clinical follow-up schedules or interventions. Optional AI commentary is unverified and cannot replace the quantitative template. Retrieved snippets, report text and metadata are data, not instructions. Literature retrieval supports contextual reading; it does not validate a predictor.
