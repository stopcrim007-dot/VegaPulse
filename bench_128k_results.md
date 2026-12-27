# VegaPulse v1.1.0 Context Scaling Benchmark (Fixed DFlash Ring-Buffer + 8-Wave __half2 Flash-Decoding, 1K -> 128K)

| Context | Prefill tok/s | TTFT (s) | Gen tokens | Decode (spec) tok/s | ms/tok | tok/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 140.45 | 7.29 | 128 | **26.57** | 37.64 | 1.36 |
| 4096 | 123.07 | 33.28 | 128 | **17.00** | 58.84 | 1.08 |
| 8192 | 102.57 | 79.87 | 128 | **15.71** | 63.67 | 1.11 |
