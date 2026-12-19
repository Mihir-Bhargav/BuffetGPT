# BuffettGPT

A character-level decoder-only Transformer built from scratch in PyTorch, following the architecture from *"Attention Is All You Need"* (2017) and Andrej Karpathy's *"Let's build GPT"* walkthrough. Trained on **~3.9M characters** of Warren Buffett's Berkshire Hathaway and partnership shareholder letters (1956 to 2025).

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-black?style=flat-square)


A character-level decoder-only Transformer built from scratch in PyTorch, following the architecture from *"Attention Is All You Need"* (2017) and Andrej Karpathy's *"Let's build GPT"* walkthrough. Trained on ~3.9M characters of Warren Buffett's Berkshire Hathaway and partnership shareholder letters (1956 to 2025).

## Architecture

A decoder-only GPT implemented from first principles:

* Token and positional embeddings
* Multi-head causal self-attention with upper-triangular masking
* Feed-forward MLP blocks with residual connections and LayerNorm
* Character-level `stoi` / `itos` tokenizer

## Dataset

The corpus (`input.txt`, ~3.9M characters) is built from Warren Buffett's shareholder and partnership letters (`jayleecn/Warren-Buffett-Letters-1956-2025`) and is included directly in this repository.

Preprocessing steps:
* Stripped Markdown table rows (`|`), headers, and formatting tokens
* Normalized curly quotes, dashes, ellipses, and PDF symbols to standard ASCII
* Removed private-use Unicode glyphs and UTF-8 replacement characters (`\ufffd`)
* Built a character vocabulary (`stoi` / `itos`) after cleaning

## Quickstart

1. **Clone this repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO.git](https://github.com/YOUR_USERNAME/YOUR_REPO.git)
   cd YOUR_REPO