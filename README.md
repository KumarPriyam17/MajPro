# Image Captioning System

A deep learning project built with PyTorch, ResNet-50, Bahdanau Attention, and LSTM for generating natural language descriptions of images.

## Project Structure
- `data/`: Dataset folder (place `Images/` and `captions.txt` here)
- `src/`: Core Python source code
  - `vocab.py`: Tokenizer and vocabulary builder
  - `dataset.py`: PyTorch Dataset and custom CollateFn
  - `models/`: Neural network modules (Encoder, Attention, Decoder)
  - `train.py`: Training script with checkpointing
  - `evaluate.py`: Greedy and beam search inference & BLEU score
- `app/`: Streamlit web application demo

## Team Roles (5 Members)
1. **Member 1 (Data Lead):** `src/vocab.py`, `src/dataset.py`
2. **Member 2 (Architecture Lead):** `src/models/`
3. **Member 3 (Training & MLOps Lead):** `src/train.py`
4. **Member 4 (Evaluation Lead):** `src/evaluate.py`
5. **Member 5 (UI & App Lead):** `app/app.py`

## Quick Start
1. Open this folder in VS Code:
   ```powershell
   code .
   ```
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Place the Flickr8k images in `data/Images/` and the caption file as `data/captions.txt`.
5. Run the web UI:
   ```powershell
   streamlit run app/app.py
   ```
