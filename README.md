# makemore WaveNet - Diagnostic Recommendations

**Current Performance**: 1.97 test loss (target: 1.993) ✓

## Issue 1: Logits Distribution (mean=-3.0, std=3.5)

### Recommendations:

1. Xavier/Glorot initialization for final output layer: `std = sqrt(2 / (fan_in + fan_out))`
2. Layer-Sequential Unit-Variance (LSUV) initialization - normalize layer outputs to variance=1
3. Logit normalization: `logits / ||logits||_2 * target_norm` (Wei et al. 2022)
4. Initialize output bias to log(character_frequencies)

## Issue 2: Update Ratios Too Small (-5.0, target: -3.0)

### Recommendations:

1. Learning rate warmup: start 1e-5, ramp to 0.0003 over first 10% epochs
2. Cosine annealing decay after warmup
3. Cyclical learning rate: oscillate between 0.0001 and 0.001 (Smith 2017)
4. Try AdamW optimizer instead of Adam
5. Explicit gradient clipping: `clip_grad_norm_(parameters, max_norm=1.0)`

**Note**: lr=0.0003 already tested best in hyperparameter search. Changes should be incremental.

## Issue 3: Vanishing Gradients in BatchNorm Biases (~10^-9)

### Recommendations:

1. Replace BatchNorm with LayerNorm (Ba et al. 2016)
2. Add residual connections: `output = layer(input) + input`
3. Per-layer learning rate scaling - higher lr for layers with small gradients
4. Monitor gradient norms per layer during training

**Note**: May not be critical since model already achieves target performance.

---

## Research Sources:

- Glorot & Bengio (2010) - Xavier initialization
- Mishkin & Matas (2016) - LSUV initialization
- Wei et al. (2022) - Logit normalization
- Smith (2017) - Cyclical learning rates
- Ba et al. (2016) - Layer normalization
- He et al. (2016) - Residual connections
- Pascanu et al. (2013) - Gradient clipping
