
from pathlib import Path
import torch
import streamlit as st

from bpe_tokenizer import BPETokenizer
from model.src.gpt_model import MiniGPT


ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(
    page_title="Mini GPT Studio V2",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def load_system():
    tokenizer = BPETokenizer.load(ROOT / "tokenizer_v3.json")

    checkpoint = torch.load(
        ROOT / "model" / "checkpoints" / "minigpt.pt",
        map_location=DEVICE,
        weights_only=True
    )

    model = MiniGPT(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        block_size=checkpoint["block_size"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return tokenizer, model


st.title("🧠 Mini GPT Studio V2")
st.caption("Custom BPE Tokenizer + Transformer Language Model")

try:
    tokenizer, model = load_system()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# Sidebar
st.sidebar.title("⚙️ Model Information")
st.sidebar.write("Device:", DEVICE)
st.sidebar.write("Vocabulary:", len(tokenizer.vocab))
st.sidebar.write("Transformer layers: 2")
st.sidebar.write("Attention heads: 4")

st.sidebar.divider()

st.sidebar.subheader("Generation Settings")

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.1,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help="Lower values make output more predictable."
)

top_k = st.sidebar.slider(
    "Top-K",
    min_value=1,
    max_value=100,
    value=40,
    help="Limits the next-token choices."
)

top_p = st.sidebar.slider(
    "Top-P",
    min_value=0.1,
    max_value=1.0,
    value=0.9,
    step=0.05,
    help="Controls probability-based token selection."
)


# Main generation area
st.header("✍️ Text Generation")

prompt = st.text_area(
    "Enter your prompt",
    "The future of technology",
    height=120
)

max_tokens = st.slider(
    "Maximum new tokens",
    min_value=10,
    max_value=150,
    value=50
)


if st.button("🚀 Generate Text", type="primary"):

    if not prompt.strip():
        st.warning("Please enter a prompt.")

    else:
        ids = tokenizer.encode(prompt)

        if not ids:
            st.warning("Prompt produced no tokens.")

        else:
            input_ids = torch.tensor(
                [ids],
                dtype=torch.long,
                device=DEVICE
            )

            with st.spinner("Generating text..."):
                with torch.no_grad():
                    output = model.generate(
                        input_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p
                    )

            generated = tokenizer.decode(output[0].tolist())

            st.subheader("Generated Output")
            st.write(generated)

            col1, col2, col3 = st.columns(3)

            col1.metric("Prompt tokens", len(ids))
            col2.metric("Generated tokens", output.shape[1] - len(ids))
            col3.metric("Temperature", temperature)


# Tokenizer playground
st.divider()

st.header("🔤 Tokenizer Playground")

analysis_text = st.text_area(
    "Enter text to analyze",
    "Hello, I am building my own GPT model.",
    key="analysis_text"
)

if st.button("Analyze Tokens"):

    token_ids = tokenizer.encode(analysis_text)

    st.write("Token IDs")
    st.code(str(token_ids))

    col1, col2 = st.columns(2)

    col1.metric("Token count", len(token_ids))
    col2.metric("Vocabulary size", len(tokenizer.vocab))

    st.write("Decoded text")
    st.write(tokenizer.decode(token_ids))


st.divider()
st.caption("Mini GPT Studio V2 | Built with Python, PyTorch and Streamlit")
