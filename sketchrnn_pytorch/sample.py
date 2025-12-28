
import torch
import numpy as np
from .model import SketchRNN

def sample_sketch(model_path, max_seq_len=250, temperature=0.1, device='cpu'):
    model = SketchRNN()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    z = torch.randn(1, model.z_size, device=device)  # Random latent vector
    prev_x = torch.zeros(1, 1, model.input_size, device=device)
    hidden = None
    strokes = []
    for _ in range(max_seq_len):
        decoder_input = torch.cat([prev_x, z.unsqueeze(1)], dim=2)
        output, hidden = model.decoder(decoder_input, hidden)
        params = model.fc_out(output.squeeze(1))
        pi = torch.softmax(params[0, :3] / temperature, dim=0).detach().cpu().numpy()
        idx = np.random.choice(len(pi), p=pi)
        mu1 = params[0, 3].item()
        mu2 = params[0, 4].item()
        sigma1 = np.exp(params[0, 3].item() / 2.0)
        sigma2 = np.exp(params[0, 4].item() / 2.0)
        rho = np.tanh(params[0, 5].item())
        cov = rho * sigma1 * sigma2
        cov_matrix = np.array([[sigma1**2, cov], [cov, sigma2**2]])
        mean = [mu1, mu2]
        xy = np.random.multivariate_normal(mean, cov_matrix)
        pen_state = torch.sigmoid(params[0, -1]).item()
        next_stroke = [xy[0], xy[1], 0, 0, 0]
        if pen_state > 0.5:
            next_stroke[4] = 1  # End of sequence
        else:
            next_stroke[2] = 1  # Pen down
        strokes.append(next_stroke)
        prev_x = torch.tensor([[[xy[0], xy[1], next_stroke[2], next_stroke[3], next_stroke[4]]]], dtype=torch.float32, device=device)
        if next_stroke[4] == 1:
            break
    return np.array(strokes)
