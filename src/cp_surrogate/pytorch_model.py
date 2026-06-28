"""PyTorch DNN scaffold for Cp prediction."""

try:
    import torch
    from torch import nn
except ImportError:  # Keeps static inspection friendly before dependencies are installed.
    torch = None
    nn = None


if nn is not None:

    class CpMLP(nn.Module):
        """Small MLP mapping four inputs to two Cp outputs."""

        def __init__(self, input_dim=4, output_dim=2, hidden_sizes=(128, 128, 64)):
            super().__init__()
            layers = []
            previous_dim = input_dim
            for hidden_dim in hidden_sizes:
                layers.append(nn.Linear(previous_dim, hidden_dim))
                layers.append(nn.ReLU())
                previous_dim = hidden_dim
            layers.append(nn.Linear(previous_dim, output_dim))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)

else:

    class CpMLP:  # type: ignore[no-redef]
        """Placeholder used before PyTorch is installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch before using CpMLP.")


def train_loop(model, train_loader, val_loader, optimizer, loss_fn, epochs, device):
    """Write the manual PyTorch training loop here."""
    raise NotImplementedError("Implement epoch loop, validation loop, and loss history.")
