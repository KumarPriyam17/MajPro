import os
import sys
import pickle
import torch
import streamlit as st
from PIL import Image

# Ensure src modules are resolvable
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from src.models import EncoderCNN, DecoderWithAttention
from src.evaluate import generate_caption
from src.vocab import build_and_save_vocab

st.set_page_config(page_title="AI Image Captioner", page_icon="🖼️", layout="centered")

st.title("🖼️ AI Image Captioning System")
st.markdown("Upload any photo, and our deep learning model will automatically generate a descriptive caption.")


def ensure_vocab_exists():
    vocab_path = os.path.join(BASE_DIR, "data", "vocab.pkl")
    if os.path.exists(vocab_path):
        return vocab_path

    captions_path = os.path.join(BASE_DIR, "data", "captions.txt")
    if not os.path.exists(captions_path):
        return None

    build_and_save_vocab(captions_path, vocab_path)
    return vocab_path


@st.cache_resource
def load_model_resources():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_path = ensure_vocab_exists()

    if not vocab_path or not os.path.exists(vocab_path):
        return None, None, None, device, None

    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)

    encoder = EncoderCNN().to(device)
    decoder = DecoderWithAttention(
        attention_dim=256,
        embed_dim=256,
        decoder_dim=512,
        vocab_size=len(vocab)
    ).to(device)

    # Search for latest checkpoint
    checkpoint_dir = os.path.join(BASE_DIR, "checkpoints")
    checkpoint_path = None
    if os.path.exists(checkpoint_dir):
        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")])
        if checkpoints:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])

    loaded_checkpoint = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(checkpoint["encoder"])
        decoder.load_state_dict(checkpoint["decoder"])
        loaded_checkpoint = os.path.basename(checkpoint_path)

    return encoder, decoder, vocab, device, loaded_checkpoint


encoder, decoder, vocab, device, loaded_checkpoint = load_model_resources()

if loaded_checkpoint:
    st.sidebar.success(f"Loaded checkpoint: {loaded_checkpoint}")
elif vocab is not None:
    st.sidebar.warning("No trained checkpoint found in /checkpoints. Untrained weights are loaded for demo.")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Generate Caption 🚀"):
        if vocab is None:
            st.error("Vocabulary file not found! Please add `data/captions.txt` or run `python -m src.train` first.")
        else:
            with st.spinner("Analyzing image features and generating caption..."):
                temp_path = os.path.join(BASE_DIR, "temp_preview.jpg")
                image.convert("RGB").save(temp_path)
                caption = generate_caption(temp_path, encoder, decoder, vocab, device=device)
                if os.path.exists(temp_path):
                    os.remove(temp_path)

                st.subheader("Generated Caption:")
                if caption.strip():
                    st.info(f"✨ **{caption.capitalize()}**")
                else:
                    st.info("✨ **(Model predicted `<EOS>` immediately — train the model with `python -m src.train` for meaningful captions.)**")
