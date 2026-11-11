import torch
import torchvision.transforms as transforms
from PIL import Image
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def generate_caption(image_path, encoder, decoder, vocab, max_len=20, device="cpu"):
    """
    Greedy search caption generator.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        features = encoder(image_tensor)
        h, c = decoder.init_hidden_state(features)
        word_idx = vocab.stoi["<SOS>"]
        caption = []

        for _ in range(max_len):
            word_tensor = torch.tensor([word_idx]).to(device)
            embed = decoder.embedding(word_tensor)
            context, _ = decoder.attention(features, h)
            lstm_input = torch.cat([embed, context], dim=1)
            h, c = decoder.lstm(lstm_input, (h, c))
            output = decoder.fc(h)
            predicted = output.argmax(dim=1).item()

            if predicted == vocab.stoi["<EOS>"]:
                break

            caption.append(vocab.itos.get(predicted, "<UNK>"))
            word_idx = predicted

    return " ".join(caption)

def compute_bleu(reference_captions, predicted_caption):
    """
    Computes BLEU-1 and BLEU-4 metrics for evaluation.
    reference_captions: list of tokenized strings, e.g., [['a', 'dog', 'running'], ...]
    predicted_caption: tokenized list of predicted words, e.g., ['a', 'dog', 'jumps']
    """
    smooth = SmoothingFunction().method1
    bleu1 = sentence_bleu(reference_captions, predicted_caption, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu4 = sentence_bleu(reference_captions, predicted_caption, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
    return round(bleu1 * 100, 2), round(bleu4 * 100, 2)
