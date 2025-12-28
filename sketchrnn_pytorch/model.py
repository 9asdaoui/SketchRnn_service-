
import torch
import torch.nn as nn
import torch.nn.functional as F

class SketchRNN(nn.Module):
    def __init__(self, input_size=5, hidden_size=256, num_layers=1, z_size=128, bidirectional=False):
        super(SketchRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.z_size = z_size
        self.bidirectional = bidirectional

        # Encoder: bidirectional LSTM
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=bidirectional)
        self.fc_mu = nn.Linear(hidden_size * (2 if bidirectional else 1), z_size)
        self.fc_sigma = nn.Linear(hidden_size * (2 if bidirectional else 1), z_size)

        # Decoder: LSTM
        self.decoder = nn.LSTM(input_size + z_size, hidden_size, num_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, 6)  # 5 for GMM params, 1 for pen state

    def encode(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.encoder(packed)
        if self.bidirectional:
            h_n = h_n.view(self.num_layers, 2, -1, self.hidden_size)
            h_n = torch.cat((h_n[-1, 0], h_n[-1, 1]), dim=1)
        else:
            h_n = h_n[-1]
        mu = self.fc_mu(h_n)
        sigma = torch.exp(self.fc_sigma(h_n) / 2.0)
        return mu, sigma

    def reparameterize(self, mu, sigma):
        eps = torch.randn_like(sigma)
        return mu + eps * sigma

    def decode(self, inputs, z, hidden=None):
        # inputs: (batch, seq_len, input_size)
        # z: (batch, z_size)
        z_repeated = z.unsqueeze(1).repeat(1, inputs.size(1), 1)
        decoder_input = torch.cat([inputs, z_repeated], dim=2)
        output, hidden = self.decoder(decoder_input, hidden)
        output = self.fc_out(output)
        return output, hidden

    def forward(self, x, lengths):
        mu, sigma = self.encode(x, lengths)
        z = self.reparameterize(mu, sigma)
        output, _ = self.decode(x, z)
        return output, mu, sigma, z

    def sample(self, z, seq_len=250, temperature=0.1, device='cpu'):
        # z: (1, z_size)
        prev_x = torch.zeros(1, 1, self.input_size, device=device)
        hidden = None
        strokes = []
        for _ in range(seq_len):
            decoder_input = torch.cat([prev_x, z.unsqueeze(1)], dim=2)
            output, hidden = self.decoder(decoder_input, hidden)
            params = self.fc_out(output.squeeze(1))
            # GMM params
            pi, mu1, mu2, sigma1, sigma2, rho = self._get_gmm_params(params, temperature)
            idx = self._sample_categorical(pi)
            x1 = self._sample_normal(mu1[idx], sigma1[idx], temperature)
            x2 = self._sample_normal(mu2[idx], sigma2[idx], temperature)
            pen_state = torch.sigmoid(params[0, -1]).item()
            prev_x = torch.tensor([[[x1, x2, 0, 0, pen_state]]], device=device)
            strokes.append(prev_x.squeeze(0).cpu().numpy())
            if pen_state > 0.5:
                break
        return strokes

    @staticmethod
    def _get_gmm_params(params, temperature):
        # params: (batch, 6)
        pi = F.softmax(params[0, :3] / temperature, dim=0).detach().cpu().numpy()
        mu1 = params[0, 3].detach().cpu().numpy()
        mu2 = params[0, 4].detach().cpu().numpy()
        sigma1 = torch.exp(params[0, 3] / 2.0).detach().cpu().numpy()
        sigma2 = torch.exp(params[0, 4] / 2.0).detach().cpu().numpy()
        rho = torch.tanh(params[0, 5]).detach().cpu().numpy()
        return pi, mu1, mu2, sigma1, sigma2, rho

    @staticmethod
    def _sample_categorical(probs):
        return torch.multinomial(torch.tensor(probs), 1).item()

    @staticmethod
    def _sample_normal(mu, sigma, temperature):
        return mu + sigma * torch.randn(1).item() * temperature

# Utility function for sequence padding
def pad_sequences(sequences, maxlen=None, dtype=torch.float32, padding='post'):
    lengths = [len(seq) for seq in sequences]
    maxlen = maxlen or max(lengths)
    batch_size = len(sequences)
    out = torch.zeros((batch_size, maxlen, sequences[0].shape[1]), dtype=dtype)
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        if padding == 'post':
            out[i, :length] = torch.tensor(seq[:length], dtype=dtype)
        else:
            out[i, -length:] = torch.tensor(seq[-length:], dtype=dtype)
    return out, lengths
