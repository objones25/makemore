"""Main entry point for makemore character-level language model."""

import os
import numpy as np
from torch.utils.data import DataLoader

from config import DEVICE
from data import load_names, train_val_test_split, MakemoreDataset
from model import MakemoreNeuralNetwork
from training import train, evaluate, generate, calculate_initial_loss
from utils import save_model, load_model, hyperparameter_search


def main():
    print(f"Using device: {DEVICE}")

    # Load and split data
    names = load_names()
    train_names, val_names, test_names = train_val_test_split(names)
    print(f'Data split: {len(train_names)} train, {len(val_names)} val, {len(test_names)} test')

    # Hyperparameter search space
    block_sizes = [8]  # WaveNet requires block_size that's power of 2 (3 halvings: 8->4->2->1)
    hidden_dims = [128, 256]  # Reduced to speed up search
    learning_rates = [0.0003, 0.001, 0.003]  # Search learning rates

    # Run hyperparameter search
    print('\n=== Hyperparameter Search ===')
    best_params, results = hyperparameter_search(
        train_names, val_names,
        block_sizes, hidden_dims, learning_rates,
        epochs=30, patience=5, batch_size=128
    )

    print(f'\n=== Best Hyperparameters ===')
    print(f'block_size: {best_params["block_size"]}')
    print(f'embed_dim: {best_params["embed_dim"]}')
    print(f'hidden_dim: {best_params["hidden_dim"]}')
    print(f'learning_rate: {best_params["lr"]}')
    print(f'epochs_trained: {best_params["epochs_trained"]}')

    # Train final model with best params AND diagnostics
    print('\n=== Training Final Model with Diagnostics ===')
    final_train_dataset = MakemoreDataset(train_names, best_params['block_size'])
    val_dataset = MakemoreDataset(val_names, best_params['block_size'])
    test_dataset = MakemoreDataset(test_names, best_params['block_size'])

    train_loader = DataLoader(final_train_dataset, batch_size=128, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model = MakemoreNeuralNetwork(
        len(final_train_dataset.stoi),
        best_params['embed_dim'],
        best_params['hidden_dim']
    )

    # Check initial loss before training
    initial_loss = calculate_initial_loss(model, train_loader)
    vocab_size = len(final_train_dataset.stoi)
    expected_initial_loss = np.log(vocab_size)
    print(f'\n=== Initial Loss Check ===')
    print(f'Initial loss: {initial_loss:.4f}')
    print(f'Expected initial loss (uniform distribution): ~{expected_initial_loss:.2f}')
    if abs(initial_loss - expected_initial_loss) > 1.0:
        print(f'WARNING: Initial loss deviates significantly from expected!')
        print(f'  This suggests initialization issues (too confident predictions).')
    else:
        print(f'Initial loss is reasonable (within 1.0 of expected)')

    trained_model, diagnostics, final_epochs = train(
        model, train_loader, best_params['lr'], epochs=50, val_loader=val_loader,
        patience=10, verbose=True, track_diagnostics=True, diagnostic_interval=50
    )

    # Final evaluation on test set
    test_loss = evaluate(trained_model, test_loader)
    train_loss = evaluate(trained_model, train_loader)
    print(f'\n=== Final Results ===')
    print(f'Train Loss: {train_loss:.4f}')
    print(f'Test Loss: {test_loss:.4f}')

    # Save the model with verification
    print('\n=== Saving Model ===')
    save_model(
        trained_model,
        'makemore_model.pt',
        best_params,
        final_train_dataset.stoi,
        final_train_dataset.itos,
        test_loss=test_loss,
        train_loss=train_loss
    )

    # Plot and SAVE diagnostics
    print('\n=== Saving Diagnostic Plots ===')
    diagnostics.plot_update_ratios()
    diagnostics.plot_activation_distributions(step=-1)
    diagnostics.plot_gradient_distributions(step=-1)
    print(f'\nAll diagnostic plots saved to: {diagnostics.save_dir}/')

    # Generate sample names
    print('\n=== Generated Names ===')
    for name in generate(trained_model, final_train_dataset.itos, best_params['block_size']):
        print(name)

    # Demonstrate model loading with verification
    print('\n=== Testing Model Loading ===')
    if os.path.exists('makemore_model.pt'):
        loaded_model, loaded_vocab, loaded_itos, loaded_params = load_model('makemore_model.pt')

        print('\n=== Generated Names from Loaded Model ===')
        for name in generate(loaded_model, loaded_itos, loaded_params['block_size']):
            print(name)
    else:
        print('ERROR: Model file does not exist!')


if __name__ == '__main__':
    main()
