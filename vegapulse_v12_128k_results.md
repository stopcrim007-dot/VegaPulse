# VegaPulse v1.2.0 vs llama-muse (llama.cpp-rocm7 + DFlash-2) — 1K -> 128K

| Context | VP Prefill (tok/s) | llama Prefill | VP Decode (tok/s) | llama Decode | VP ms/tok | VP tok/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 139.71 | 181.92 | **25.37** | 69.56 | 39.41 | 1.32 |
| 4096 | 124.15 | 260.11 | **17.21** | 31.42 | 58.10 | 1.12 |
| 8192 | 109.33 | 269.23 | **16.93** | 31.50 | 59.08 | 1.24 |
