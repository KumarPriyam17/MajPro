import os
import sys
import pickle
import torch
import streamlit as st
from PIL import Image

# Ensure src modules are resolvable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import EncoderCNN, DecoderWithAttention
from src.evaluate import generate_caption

st.set_page_config(page_title="AI Image Captioner", page_icon="🖼️", layout="centered")

st.title("🖼️ AI Image Captioning System")
st.markdown("Upload any photo, and our deep learning model will automatically generate a descriptive caption.")

@st.cache_resource
def load_model_resources():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_path = os.path.join("data", "vocab.pkl")

    if not os.path.exists(vocab_path):
        return None, None, None, device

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
    checkpoint_dir = "checkpoints"
    checkpoint_path = None
    if os.path.exists(checkpoint_dir):
        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")])
        if checkpoints:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])

    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        encoder.load_state_dict(checkpoint["encoder"])
        decoder.load_state_dict(checkpoint["decoder"])
        st.sidebar.success(f"Loaded checkpoint: {os.path.basename(checkpoint_path)}")
    else:
        st.sidebar.warning("No trained checkpoint found yet in /checkpoints. (Untrained weights loaded for demo)")

    return encoder, decoder, vocab, device

encoder, decoder, vocab, device = load_model_resources()

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Generate Caption 🚀"):
        if vocab is None:
            st.error("Vocabulary file not found! Please run the training script first to create `data/vocab.pkl`.")
        else:
            with st.spinner("Analyzing image features and generating caption..."):
                temp_path = "temp_preview.jpg"
                image.save(temp_path)
                caption = generate_caption(temp_path, encoder, decoder, vocab, device=device)
                if os.path.exists(temp_path):
                    os.remove(temp_path)

                st.subheader("Generated Caption:")
                st.info(f"✨ **{caption.capitalize()}**")
