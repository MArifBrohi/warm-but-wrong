# Third-party code and model weights (outside data/raw), recorded 15 Nov 2026

| Item | Source | Version / revision | Location | SHA-256 |
|---|---|---|---|---|
| SocioT/HumT code (Cheng, Yu & Jurafsky 2025) | github.com/myracheng/humtdumt (CC0-1.0) | commit cd677776eff1cc47eadb1d9d4b4be6454a9d52ca | third_party/humtdumt/ (read-only) | tarball 3802ac83c81061b70e1732fd616e59f7552aeabd71788570be821134a97ac53b; per-file: third_party/humtdumt_SHA256SUMS |
| GPT-2 (SocioT scorer) | HF openai-community/gpt2 (the code's "gpt2" id resolves here) | revision 607a30d783dfa663caf39e06633721c8d4cfcd7e | HF cache | model.safetensors 248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707 |
| Detoxify | PyPI detoxify | 0.5.4 (installed into research-env; only this package was added) | research-env | n/a |
| Detoxify "original" weights | github.com/unitaryai/detoxify release v0.1-alpha, toxic_original-c1212f89.ckpt | v0.1-alpha | ~/.cache/torch/hub/checkpoints/ | c1212f89ac23307ab33932ce29dc446a6e030fb3f384a500890bbe662b7b544a |
| bert-base-uncased (Detoxify tokenizer/config) | HF bert-base-uncased | revision 86b5e0934494bd15c9632b12f734a8a67f723594 | HF cache | n/a |
| statsmodels | PyPI | 0.15.0 (+ scipy 1.18.1, patsy 1.0.3, formulaic 1.2.2) | research-env | n/a |

Environment at download: torch 2.15.0, transformers 5.22.1 (unchanged by these installs).
