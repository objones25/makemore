"""Training diagnostics and visualization utilities."""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt


class TrainingDiagnostics:
    """Track and visualize training diagnostics."""

    def __init__(self, save_dir='diagnostics'):
        self.update_ratios = []  # List of lists, one per parameter
        self.activation_stats = []
        self.gradient_stats = []
        self.save_dir = save_dir

        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

    def record_update_ratio(self, model, lr):
        """Record the update:data ratio for each parameter."""
        ratios = []
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None and p.ndim >= 2:  # Only track weights, not biases
                    update = lr * p.grad
                    ratio = (update.std() / p.data.std()).log10().item()
                    ratios.append(ratio)
        self.update_ratios.append(ratios)

    def record_activation_stats(self, activations):
        """Record statistics of activations."""
        stats = {}
        for name, tensor in activations.items():
            if tensor.numel() > 0:
                stats[name] = {
                    'mean': tensor.mean().item(),
                    'std': tensor.std().item(),
                    'min': tensor.min().item(),
                    'max': tensor.max().item(),
                }
                # Calculate saturation for activations (values near boundaries)
                if 'relu' in name.lower() or 'leaky_relu' in name.lower():
                    # For ReLU: measure dead neurons (exactly 0)
                    # For LeakyReLU: measure near-dead neurons (very close to 0)
                    if 'leaky' in name.lower():
                        # For LeakyReLU with alpha=0.01, check if |activation| < 0.01
                        stats[name]['saturation'] = (tensor.abs() < 0.01).float().mean().item() * 100
                    else:
                        # For standard ReLU, check for exactly 0
                        stats[name]['saturation'] = (tensor == 0).float().mean().item() * 100
                elif 'tanh' in name.lower():
                    # For tanh, saturation is % near -1 or 1 (bad for gradients)
                    stats[name]['saturation'] = (tensor.abs() > 0.97).float().mean().item() * 100
        self.activation_stats.append(stats)

    def record_gradient_stats(self, model):
        """Record statistics of gradients."""
        stats = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                stats[name] = {
                    'mean': param.grad.mean().item(),
                    'std': param.grad.std().item(),
                    'min': param.grad.min().item(),
                    'max': param.grad.max().item(),
                }
        self.gradient_stats.append(stats)

    def plot_update_ratios(self, param_names=None):
        """Plot update:data ratios over time and SAVE to file."""
        if not self.update_ratios:
            print("No update ratios recorded")
            return

        plt.figure(figsize=(12, 6))
        ratios_array = np.array(self.update_ratios)

        for i in range(ratios_array.shape[1]):
            plt.plot(ratios_array[:, i], alpha=0.7, label=f'Param {i}')

        plt.axhline(y=-3, color='k', linestyle='--', label='Target: 1e-3')
        plt.xlabel('Training Step')
        plt.ylabel('log10(update:data ratio)')
        plt.title('Parameter Update:Data Ratios Over Time')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        # SAVE THE FIGURE
        save_path = os.path.join(self.save_dir, 'update_ratios.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved update ratios plot to {save_path}')
        plt.close()

    def plot_activation_distributions(self, step=-1):
        """Plot activation distributions at a specific step and SAVE to file."""
        if not self.activation_stats:
            print("No activation stats recorded")
            return

        stats = self.activation_stats[step]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Mean
        ax = axes[0, 0]
        names = list(stats.keys())
        means = [stats[name]['mean'] for name in names]
        ax.bar(range(len(names)), means)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('Activation Means')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)

        # Std
        ax = axes[0, 1]
        stds = [stats[name]['std'] for name in names]
        ax.bar(range(len(names)), stds)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('Activation Std Devs')
        ax.axhline(y=1, color='k', linestyle='--', alpha=0.3, label='Target: 1.0')
        ax.legend()

        # Range
        ax = axes[1, 0]
        mins = [stats[name]['min'] for name in names]
        maxs = [stats[name]['max'] for name in names]
        x = range(len(names))
        ax.scatter(x, mins, label='Min', alpha=0.6)
        ax.scatter(x, maxs, label='Max', alpha=0.6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('Activation Ranges')
        ax.legend()

        # Saturation / Dead neurons
        ax = axes[1, 1]
        saturations = [stats[name].get('saturation', 0) for name in names]
        ax.bar(range(len(names)), saturations)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('LeakyReLU: Near-Zero % (|x|<0.01), Tanh: Saturation % (|x|>0.97)')
        ax.axhline(y=50, color='orange', linestyle='--', alpha=0.3, label='Warning: >50% (too sparse)')
        ax.axhline(y=70, color='r', linestyle='--', alpha=0.3, label='Critical: >70% (dying neurons)')
        ax.legend()

        plt.tight_layout()

        # SAVE THE FIGURE
        save_path = os.path.join(self.save_dir, 'activation_distributions.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved activation distributions plot to {save_path}')
        plt.close()

    def plot_gradient_distributions(self, step=-1):
        """Plot gradient distributions at a specific step and SAVE to file."""
        if not self.gradient_stats:
            print("No gradient stats recorded")
            return

        stats = self.gradient_stats[step]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Gradient means
        ax = axes[0]
        names = list(stats.keys())
        means = [stats[name]['mean'] for name in names]
        ax.bar(range(len(names)), means)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('Gradient Means')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)

        # Gradient std devs
        ax = axes[1]
        stds = [stats[name]['std'] for name in names]
        ax.bar(range(len(names)), stds, log=True)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_title('Gradient Std Devs (log scale)')

        plt.tight_layout()

        # SAVE THE FIGURE
        save_path = os.path.join(self.save_dir, 'gradient_distributions.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved gradient distributions plot to {save_path}')
        plt.close()
