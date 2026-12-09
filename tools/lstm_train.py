"""
LSTM training used by export_models.py (needs PyTorch).

Same network and training as LSTM_model.ipynb, except that the network outputs
every day from 1 to 90 days ahead (a continuous forecast path) instead of only
the five evaluation horizons.
"""
import numpy as np

import forecast_core as fc


def train_lstm(daily, depth, spec, seed, fit_end, horizons=fc.H_ALL):
    """Train one network on data up to `fit_end` for a fixed number of epochs.
    Returns (weights, scales, check_inputs, check_outputs)."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    horizons = np.asarray(horizons)
    max_h = int(horizons.max())

    y = daily[f"SMVWC_{depth}_CM"]
    temp = daily[f"ST_{depth}_CM"]
    n_fit = daily.index.get_loc(fit_end) + 1
    scales = {"y_mean": float(y[:n_fit].mean()), "y_std": float(y[:n_fit].std(ddof=0)),
              "t_mean": float(temp[:n_fit].mean()), "t_std": float(temp[:n_fit].std(ddof=0))}

    yv = y.values
    change = np.full((len(yv), len(horizons)), np.nan)
    for k, h in enumerate(horizons):
        change[:-h, k] = yv[h:] - yv[:-h]
    change_std = np.nanstd(change[: n_fit - max_h], axis=0)
    scales["change_std"] = [float(s) for s in change_std]
    target = (change / change_std).astype(np.float32)
    inputs = fc.lstm_inputs(y, temp, scales)

    L = spec["lookback"]
    rows = np.arange(L - 1, n_fit - max_h)   # every target inside the fit period
    X = torch.from_numpy(np.stack([inputs[i - L + 1: i + 1] for i in rows]))
    Y = torch.from_numpy(target[rows])

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, spec["hidden"], num_layers=spec["layers"], batch_first=True,
                                dropout=spec["dropout"] if spec["layers"] > 1 else 0.0)
            self.drop = nn.Dropout(spec["dropout"])
            self.head = nn.Linear(spec["hidden"], len(horizons))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1]))

    net = LSTMNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(spec["epochs"]):
        net.train()
        order = torch.randperm(len(X))
        for b in range(0, len(X), 64):
            idx = order[b: b + 64]
            opt.zero_grad()
            loss_fn(net(X[idx]), Y[idx]).backward()
            opt.step()
    net.eval()
    weights = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    with torch.no_grad():
        check = net(X[-5:]).numpy()
    return weights, scales, X[-5:].numpy(), check
