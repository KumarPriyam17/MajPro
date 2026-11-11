import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from src.dataset import get_loader
from src.models import EncoderCNN, DecoderWithAttention

def train(
    root_dir="data/Images",
    captions_file="data/captions.txt",
    num_epochs=10,
    batch_size=32,
    learning_rate=3e-4,
    checkpoint_dir="checkpoints"
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_loader, dataset = get_loader(
        root_dir=root_dir,
        captions_file=captions_file,
        transform=transform,
        batch_size=batch_size
    )

    # Save vocabulary for inference
    vocab_path = os.path.join("data", "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(dataset.vocab, f)
    print(f"Vocabulary saved to {vocab_path} (size: {len(dataset.vocab)})")

    encoder = EncoderCNN().to(device)
    decoder = DecoderWithAttention(
        attention_dim=256,
        embed_dim=256,
        decoder_dim=512,
        vocab_size=len(dataset.vocab)
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=dataset.vocab.stoi["<PAD>"])
    optimizer = optim.Adam(decoder.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        encoder.eval()
        decoder.train()

        total_loss = 0.0
        for idx, (imgs, captions) in enumerate(train_loader):
            imgs = imgs.to(device)
            captions = captions.to(device)

            with torch.no_grad():
                features = encoder(imgs)

            outputs, _ = decoder(features, captions)
            targets = captions[:, 1:]

            loss = criterion(
                outputs.view(-1, outputs.size(-1)),
                targets.contiguous().view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if (idx + 1) % 50 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"--- Epoch [{epoch + 1}/{num_epochs}] Finished with Avg Loss: {avg_loss:.4f} ---")

        # Save checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth")
        torch.save({
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loss": avg_loss
        }, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

if __name__ == "__main__":
    train()
