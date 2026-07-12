---
title: Attention Visualizer
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
license: mit
---

# 🔍 Attention Visualizer

An interactive tool for inspecting the self-attention weights of small
transformer language models, built with [Gradio](https://gradio.app),
[Transformers](https://huggingface.co/docs/transformers), and
[Plotly](https://plotly.com/python/).

## What it does

1. **Pick a model** from the dropdown. Models load lazily on first selection
   and stay cached in memory, so switching back is instant.
2. **Type a sentence.** It is tokenized with the model's own tokenizer, so the
   heatmap axes show the real tokens — subword pieces, and special tokens like
   `[CLS]`/`[SEP]` (BERT-style) or `<s>`/`</s>` (RoBERTa) included.
3. **Choose a layer and head.** The slider ranges adapt automatically to the
   selected model's architecture (`num_hidden_layers` × `num_attention_heads`).
4. **Read the heatmap.** Rows are query tokens, columns are key tokens; hover
   any cell to see the token pair and the exact attention weight. Causal
   models (GPT-2 family) show the characteristic lower-triangular pattern.

Switch the view to **"All heads in layer"** to see every head of the selected
layer side by side on a shared color scale — an easy way to spot heads that
specialize (previous-token heads, positional heads, delimiter heads, …).

## Supported models

| Model | Type | Layers | Heads |
|---|---|---|---|
| `gpt2` | causal LM | 12 | 12 |
| `distilgpt2` | causal LM | 6 | 12 |
| `bert-base-uncased` | masked LM | 12 | 12 |
| `distilbert-base-uncased` | masked LM | 6 | 12 |
| `roberta-base` | masked LM | 12 | 12 |

All models are small enough to run on the free CPU hardware of a Hugging Face
Space. They are loaded with `output_attentions=True` and
`attn_implementation="eager"` so that attention weights are actually returned.

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the URL Gradio prints (default `http://127.0.0.1:7860`).
