# Source release validation

Validation performed on CPU. No model inference or feature extraction was executed.

- 383 source/specification artifacts; 367 Python files parse.
- All 367 Python ASTs preserve the original structure, imports and numeric constants after masking deployment string literals. Original and release hashes are recorded in `experiments/SOURCE_MANIFEST.json`.
- All sources stage successfully with configured external paths; repeated staging is idempotent; differing existing files are protected.
- Eight CPU tests pass (`python -m pytest -q`).
- Sensitive-pattern scan found no embedded credentials, internal absolute paths, private host aliases or email addresses in the added experiment sources/specifications.
- Existing completed measurements were copied into an isolated external validation directory; only report generation ran. Original run directories were preserved.

## Reconstructed artifacts

| Artifact | Comparison | Original SHA256 |
|---|---|---|
| `cataframe-chapter6-efficiency-20261213-r1/reports/main.csv` | Byte-identical | `0178e5eec46d57664e779acb9cc529120ebb997c887d0abaceaa2334aeef525a` |
| `cataframe-chapter6-efficiency-20261213-r1/reports/paired.csv` | Byte-identical | `2f4e767205c8111e5ee4fbd3f06112bae18ca29b0406aa23fa44346fd9f31d0b` |
| `cataframe-chapter6-efficiency-20261213-r1/reports/paired_summary.json` | Byte-identical | `8e2793c4ed796265cfcb27d9115b563126d010c603616eb72dfb5c7a63cf0d2f` |
| `cataframe-chapter6-efficiency-20261213-r1/reports/per_video.csv` | Identical after replacing the temporary source-location prefix | `a2b43f5a450b3622ff22c0ccd50226461a332eaf05b3ddb6a67cb911c32ed481` |
| `cataframe-chapter6-cost-20261213-r1/reports/cost_per_video.csv` | Byte-identical | `6bcad7c3470710a7251935fc401870f4b8cf7c4e96a0305119614b1713d27940` |
| `cataframe-chapter6-cost-20261213-r1/reports/cost_summary.csv` | Byte-identical | `484b9b4ceee00c6f3dca891cc62bd063d7a9e2bd9d2d74ae842eac0105c933ed` |

Efficiency reconstruction also generated PNG/PDF curves, the ablation table and failure record. Cost reconstruction used 120 warm rows, 10 video bases and 8 hardware/load records. Bootstrap reconstruction uses the existing seeded 10,000-sample per-video paired implementation.

GPU extraction/inference and external upstream adapters were not rerun during source packaging. Reproduction requires external data, original run artifacts or newly prepared manifests/queues, exact cached model weights, and pinned upstream checkouts; see `REPRODUCIBILITY.md`.
