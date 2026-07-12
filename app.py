"""Interactive attention visualizer for small transformer models.

Pick a model, type a sentence, choose a layer and head, and inspect the
attention weights as an interactive heatmap. Runs comfortably on a free
Hugging Face Space (CPU, small models only).
"""

import gradio as gr
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from transformers import AutoModel, AutoTokenizer

MODELS = [
    "gpt2",
    "distilgpt2",
    "bert-base-uncased",
    "distilbert-base-uncased",
    "roberta-base",
]

DEFAULT_MODEL = "gpt2"
DEFAULT_SENTENCE = "The quick brown fox jumps over the lazy dog."
MAX_TOKENS = 64

SINGLE_HEAD = "Single head"
ALL_HEADS = "All heads in layer"

# Sequential single-hue ramp: attention weight is a magnitude.
COLORSCALE = "Blues"

# name -> (tokenizer, model); models are loaded on first selection and kept
# in memory so switching back is instant.
_cache: dict[str, tuple] = {}


def get_model(name: str):
    if name not in _cache:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(
            name,
            output_attentions=True,
            attn_implementation="eager",
        )
        model.eval()
        _cache[name] = (tokenizer, model)
    return _cache[name]


def model_dims(name: str) -> tuple[int, int]:
    """(num_layers, num_heads) — canonical config names work across
    architectures via each config's attribute_map."""
    _, model = get_model(name)
    return model.config.num_hidden_layers, model.config.num_attention_heads


def display_tokens(tokens: list[str]) -> list[str]:
    """Make raw tokenizer tokens readable while keeping subword and special
    markers ([CLS], <s>, ##...) visible."""
    out = []
    for t in tokens:
        if t.startswith("Ġ") or t.startswith("▁"):
            t = t[1:] or "␣"
        out.append(t)
    return out


def compute_attention(model_name: str, sentence: str):
    """Forward pass; returns (attentions tuple, axis labels)."""
    if not sentence or not sentence.strip():
        raise gr.Error("Please enter a sentence.")
    tokenizer, model = get_model(model_name)
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_TOKENS,
    )
    with torch.no_grad():
        outputs = model(**inputs)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return outputs.attentions, display_tokens(tokens)


def _hover_text(labels: list[str]) -> list[list[str]]:
    return [
        [f"query: {qi}<br>key: {kj}" for kj in labels]
        for qi in labels
    ]


def _token_axis(fig, labels: list[str], **kwargs):
    """Numeric axes with token tick labels: duplicate tokens in a sentence
    must stay distinct positions, which categorical axes would merge."""
    ticks = dict(tickvals=list(range(len(labels))), ticktext=labels)
    fig.update_xaxes(**ticks, tickangle=45, **kwargs)
    fig.update_yaxes(**ticks, autorange="reversed", **kwargs)


def single_head_figure(attn, labels: list[str], layer: int, head: int) -> go.Figure:
    n = len(labels)
    fig = go.Figure(
        go.Heatmap(
            z=attn[head].tolist(),
            x=list(range(n)),
            y=list(range(n)),
            text=_hover_text(labels),
            hovertemplate="%{text}<br>weight: %{z:.3f}<extra></extra>",
            colorscale=COLORSCALE,
            zmin=0.0,
            colorbar=dict(title="weight", thickness=12, outlinewidth=0),
        )
    )
    _token_axis(fig, labels)
    # square cells: an attention matrix is n×n and should look like it;
    # shrink the x domain leftward so the matrix stays beside its row labels
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_xaxes(constrain="domain", constraintoward="left")
    fig.update_layout(
        title=f"Layer {layer}, head {head} — query (rows) attending to key (columns)",
        template="plotly_white",
        height=max(480, 26 * n + 160),
        margin=dict(l=40, r=40, t=60, b=40),
        xaxis_title="key",
        yaxis_title="query",
    )
    return fig


def all_heads_figure(layer_attn, labels: list[str], layer: int) -> go.Figure:
    n_heads = layer_attn.shape[0]
    cols = 4
    rows = -(-n_heads // cols)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[f"head {h}" for h in range(n_heads)],
        horizontal_spacing=0.03,
        vertical_spacing=0.10,
    )
    n = len(labels)
    hover = _hover_text(labels)
    # One shared scale across the layer so strong and diffuse heads are
    # directly comparable.
    zmax = float(layer_attn.max())
    for h in range(n_heads):
        fig.add_trace(
            go.Heatmap(
                z=layer_attn[h].tolist(),
                x=list(range(n)),
                y=list(range(n)),
                text=hover,
                hovertemplate=(
                    f"head {h}<br>%{{text}}<br>weight: %{{z:.3f}}<extra></extra>"
                ),
                colorscale=COLORSCALE,
                zmin=0.0,
                zmax=zmax,
                showscale=(h == 0),
                colorbar=dict(title="weight", thickness=12, outlinewidth=0),
            ),
            row=h // cols + 1,
            col=h % cols + 1,
        )
    # Token labels would be unreadable at this size; hover carries identity.
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    fig.update_layout(
        title=f"Layer {layer} — all {n_heads} heads (shared color scale)",
        template="plotly_white",
        height=240 * rows + 120,
        margin=dict(l=30, r=30, t=80, b=30),
    )
    return fig


def visualize(model_name: str, sentence: str, layer: int, head: int, view: str):
    attentions, labels = compute_attention(model_name, sentence)
    layer = min(int(layer), len(attentions) - 1)
    layer_attn = attentions[layer][0]  # (heads, seq, seq)
    if view == ALL_HEADS:
        return all_heads_figure(layer_attn, labels, layer)
    head = min(int(head), layer_attn.shape[0] - 1)
    return single_head_figure(layer_attn, labels, layer, head)


def on_model_change(model_name: str):
    """Lazily load the selected model and resize the sliders to its config."""
    n_layers, n_heads = model_dims(model_name)
    return (
        gr.Slider(maximum=n_layers - 1, value=0),
        gr.Slider(maximum=n_heads - 1, value=0),
        f"**{model_name}**: {n_layers} layers × {n_heads} heads (0-indexed)",
    )


def on_view_change(view: str):
    return gr.Slider(visible=(view == SINGLE_HEAD))


with gr.Blocks(title="Attention Visualizer") as demo:
    gr.Markdown(
        "# 🔍 Attention Visualizer\n"
        "Pick a model, type a sentence, and inspect the self-attention "
        "weights of any layer and head. Axes are labeled with the model's "
        "actual tokens (including special tokens like `[CLS]`/`<s>`); hover "
        "a cell for the exact weight."
    )
    with gr.Row():
        model_dd = gr.Dropdown(MODELS, value=DEFAULT_MODEL, label="Model")
        sentence_tb = gr.Textbox(
            value=DEFAULT_SENTENCE,
            label="Sentence",
            placeholder="Type a sentence…",
            scale=2,
        )
    with gr.Row():
        layer_sl = gr.Slider(0, 11, step=1, value=0, label="Layer")
        head_sl = gr.Slider(0, 11, step=1, value=0, label="Head")
        view_radio = gr.Radio(
            [SINGLE_HEAD, ALL_HEADS], value=SINGLE_HEAD, label="View"
        )
    model_info = gr.Markdown()
    run_btn = gr.Button("Visualize", variant="primary")
    plot = gr.Plot(label="Attention weights")

    model_dd.change(
        on_model_change, inputs=model_dd, outputs=[layer_sl, head_sl, model_info]
    )
    view_radio.change(on_view_change, inputs=view_radio, outputs=head_sl)

    run_inputs = [model_dd, sentence_tb, layer_sl, head_sl, view_radio]
    run_btn.click(visualize, inputs=run_inputs, outputs=plot)
    sentence_tb.submit(visualize, inputs=run_inputs, outputs=plot)

    demo.load(
        on_model_change, inputs=model_dd, outputs=[layer_sl, head_sl, model_info]
    ).then(visualize, inputs=run_inputs, outputs=plot)


if __name__ == "__main__":
    demo.launch()
