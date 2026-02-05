"""Neural network model for character-level language modeling."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MakemoreNeuralNetwork(nn.Module):
    """
    Character-level language model using hierarchical WaveNet-style architecture.

    Based on Karpathy's makemore Part 5:
    - Hierarchically fuses characters instead of crushing them all at once
    - For block_size=8: processes 2->4->8 in tree structure
    - Each layer: flatten_consecutive(2) -> Linear -> BatchNorm -> LeakyReLU

    Architecture for block_size=8:
    [8 chars] -> embed -> [8, embed_dim]
    -> flatten_consec(2) -> [4, embed_dim*2] -> Linear -> [4, hidden_dim] -> BN -> LeakyReLU
    -> flatten_consec(2) -> [2, hidden_dim*2] -> Linear -> [2, hidden_dim] -> BN -> LeakyReLU
    -> flatten_consec(2) -> [1, hidden_dim*2] -> Linear -> [hidden_dim] -> BN -> LeakyReLU
    -> Linear -> [vocab_size]
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Hierarchical layers (designed for block_size=8):
        # Layer 1: Process bigrams (pairs of characters)
        self.linear1 = nn.Linear(embedding_dim * 2, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        # Layer 2: Process 4-grams (pairs of bigrams)
        self.linear2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # Layer 3: Process 8-grams (pairs of 4-grams)
        self.linear3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        # Output layer
        self.linear_out = nn.Linear(hidden_dim, vocab_size)

        # Store activations for diagnostics
        self.activations = {}

        self._init_weights()

    def _init_weights(self):
        """Kaiming initialization for all weights."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

        # Scale down output layer for stable initialization
        with torch.no_grad():
            self.linear_out.weight *= 0.3
            self.linear_out.bias *= 0.3

    def flatten_consecutive(self, x, n=2):
        """
        Flatten consecutive n elements along sequence dimension.

        Input: (batch, seq_len, channels)
        Output: (batch, seq_len//n, channels*n)

        For n=2: [batch, 8, C] -> [batch, 4, C*2] (groups consecutive pairs)
        """
        B, T, C = x.shape
        # Use reshape instead of view - handles non-contiguous tensors
        x = x.reshape(B, T // n, C * n)

        # Squeeze out dimension if it becomes 1 (final layer)
        if x.shape[1] == 1:
            x = x.squeeze(1)  # [batch, 1, C] -> [batch, C]

        return x

    def forward(self, x, store_activations=False):
        # Embedding: (batch, seq_len) -> (batch, seq_len, embed_dim)
        x = self.embedding(x)
        if store_activations:
            self.activations['embedding'] = x.detach()

        # Layer 1: Process bigrams
        # [batch, 8, embed_dim] -> [batch, 4, embed_dim*2]
        x = self.flatten_consecutive(x, n=2)
        x = self.linear1(x)  # [batch, 4, hidden_dim]

        # BatchNorm handles both 2D and 3D tensors
        if x.dim() == 3:
            # 3D: transpose to (batch, channels, seq_len) for BatchNorm1d
            B, T, C = x.shape
            x = x.transpose(1, 2)  # [batch, hidden_dim, 4]
            x = self.bn1(x)
            x = x.transpose(1, 2)  # [batch, 4, hidden_dim]
        else:
            # 2D: apply directly
            x = self.bn1(x)

        x = F.leaky_relu(x, negative_slope=0.01)
        if store_activations:
            self.activations['layer1'] = x.detach()

        # Layer 2: Process 4-grams
        # [batch, 4, hidden_dim] -> [batch, 2, hidden_dim*2]
        x = self.flatten_consecutive(x, n=2)
        x = self.linear2(x)  # [batch, 2, hidden_dim]

        if x.dim() == 3:
            B, T, C = x.shape
            x = x.transpose(1, 2)
            x = self.bn2(x)
            x = x.transpose(1, 2)
        else:
            x = self.bn2(x)

        x = F.leaky_relu(x, negative_slope=0.01)
        if store_activations:
            self.activations['layer2'] = x.detach()

        # Layer 3: Process 8-grams
        # [batch, 2, hidden_dim] -> [batch, hidden_dim*2] (squeeze happens in flatten_consecutive)
        x = self.flatten_consecutive(x, n=2)
        x = self.linear3(x)  # [batch, hidden_dim]

        # Should always be 2D here after squeeze
        x = self.bn3(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        if store_activations:
            self.activations['layer3'] = x.detach()

        # Output layer
        logits = self.linear_out(x)  # [batch, vocab_size]
        if store_activations:
            self.activations['logits'] = logits.detach()

        return logits
