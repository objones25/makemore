"""Training, evaluation, and generation functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DEVICE
from diagnostics import TrainingDiagnostics


def calculate_initial_loss(model, dataloader, device=DEVICE):
    """
    Calculate the initial loss before any training.

    For a properly initialized network, this should be close to -log(1/vocab_size).
    For vocab_size=27, this is approximately 3.30.
    """
    model = model.to(device)
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        # Use just the first batch to check initialization
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, store_activations=False)
            loss = loss_fn(logits, y)
            return loss.item()


def train(model, dataloader, lr, epochs, val_loader=None, patience=5, verbose=True,
          device=DEVICE, track_diagnostics=False, diagnostic_interval=100):
    """Train model with optional diagnostics tracking.

    Args:
        model: The neural network model
        dataloader: Training data loader
        lr: Learning rate
        epochs: Maximum number of epochs
        val_loader: Validation data loader for early stopping
        patience: Number of epochs without improvement before stopping
        verbose: Whether to print progress
        device: Device to train on
        track_diagnostics: Whether to track training diagnostics
        diagnostic_interval: How often to record diagnostics (in steps)

    Returns:
        model: Trained model
        diagnostics: TrainingDiagnostics object (or None)
        epochs_trained: Actual number of epochs trained
    """
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    diagnostics = TrainingDiagnostics() if track_diagnostics else None

    best_val_loss = float('inf')
    best_state = None
    epochs_without_improvement = 0

    step = 0
    for epoch in range(epochs):
        model.train()

        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            # Skip batches with size 1
            if x.size(0) == 1:
                continue

            # Forward pass with activation tracking if diagnostics enabled
            store_act = track_diagnostics and (step % diagnostic_interval == 0)
            logits = model(x, store_activations=store_act)
            loss = loss_fn(logits, y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Record diagnostics before optimizer step
            if track_diagnostics and (step % diagnostic_interval == 0):
                diagnostics.record_activation_stats(model.activations)
                diagnostics.record_gradient_stats(model)
                diagnostics.record_update_ratio(model, lr)

            optimizer.step()
            total_loss += loss.item()
            step += 1

        avg_loss = total_loss / len(dataloader)

        # Early stopping check
        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device)
            if verbose:
                print(f'epoch {epoch+1}: train_loss = {avg_loss:.4f}, val_loss = {val_loss:.4f}')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    if verbose:
                        print(f'Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)')
                    break
        else:
            if verbose:
                print(f'epoch {epoch+1}: loss = {avg_loss:.4f}')

    # Restore best model if early stopping was used
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    # Return actual number of epochs trained
    epochs_trained = epoch + 1
    return model, diagnostics, epochs_trained


@torch.inference_mode()
def evaluate(model, dataloader, device=DEVICE):
    """Evaluate model and return average loss."""
    model.eval()

    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x, store_activations=False)
        loss = loss_fn(logits, y)
        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.inference_mode()
def generate(model, itos, block_size, num_names=10, max_len=20, device=DEVICE):
    """Generate names using the model.

    Args:
        model: Trained model
        itos: Index to character mapping
        block_size: Context window size
        num_names: Number of names to generate
        max_len: Maximum length of each name
        device: Device to run on

    Returns:
        List of generated name strings
    """
    model.eval()

    names = []
    for _ in range(num_names):
        context = [0] * block_size
        name = []
        for _ in range(max_len):
            x = torch.tensor([context]).to(device)
            logits = model(x, store_activations=False)
            probs = F.softmax(logits, dim=-1)
            ix = torch.multinomial(probs, num_samples=1).item()
            if ix == 0:  # '.' means end of name
                break
            name.append(itos[ix])
            context = context[1:] + [ix]
        names.append(''.join(name))

    return names
