import torch
import torch.nn as nn
from .attention import Attention

class DecoderWithAttention(nn.Module):
    def __init__(self, attention_dim, embed_dim, decoder_dim, vocab_size, encoder_dim=2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

        # Projections to initialize LSTM hidden and cell state
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)

    def init_hidden_state(self, encoder_out):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = torch.tanh(self.init_h(mean_encoder_out))
        c = torch.tanh(self.init_c(mean_encoder_out))
        return h, c

    def forward(self, encoder_out, captions):
        batch_size = encoder_out.size(0)
        seq_len = captions.size(1) - 1

        embeddings = self.embedding(captions)
        h, c = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(batch_size, seq_len, self.vocab_size).to(encoder_out.device)
        alphas = torch.zeros(batch_size, seq_len, encoder_out.size(1)).to(encoder_out.device)

        for t in range(seq_len):
            context, alpha = self.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            preds = self.fc(h)
            predictions[:, t, :] = preds
            alphas[:, t, :] = alpha

        return predictions, alphas
