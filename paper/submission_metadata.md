# Submission Metadata

- **Title:** BFG-Diff v5.2c: Breaking the Conditional-Independence Ceiling in <1% Weight-Tied Block-Diffusion Speculative Decoding
- **Authors:** Barath B (ORCID: 0009-0008-8195-539X), Benjamin Bruce M, Dhinesh Kumar J, Sathish D
- **Primary Category:** `cs.LG`
- **Secondary Categories:** `cs.CL`, `cs.DC`
- **Keywords:** Speculative Decoding, Block Diffusion, Weight-Tied PEFT, CUDA Graphs, LLM Inference
- **TL;DR (<250 chars):** BFG-Diff v5.2c breaks the 1-step block-diffusion ceiling using batched K=2 concrete B-Fork refinement in one static CUDA graph, achieving 2.42 alpha on 1.5B (3.05x HF) and a 3B crossover up to 2.43x HF / 1.77x Q=1 on GSM8K.
