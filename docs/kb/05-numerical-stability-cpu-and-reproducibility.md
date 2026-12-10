# Numerical Stability, CPU Execution and Reproducibility (Topics 17–19)

## 17. Numerical stability and gradient problems
Floating-point values have finite range and precision. Exponentials can overflow; tiny values can underflow; log(0) is undefined. Use max-subtracted softmax/log-sum-exp, stable logit-based cross-entropy, small epsilons only where mathematically justified, and finite-value checks.

Vanishing gradients become very small through repeated chain-rule products, slowing early-layer learning. Exploding gradients become excessively large and destabilize updates. Potential remedies include suitable initialization, activation choice, normalization, residual paths in deeper networks, and gradient clipping. These are not all relevant to a small MLP.

## 18. Reproducible experiments
Use a seeded pseudorandom generator, deterministic data ordering, recorded hyperparameters, and explicit split membership. Record model architecture, optimizer, learning rate, epochs, batch size, seed, loss, and evaluation partition. Browser or hardware differences can still introduce small floating-point variation.

## 19. CPU neural-network training
Small dense networks and toy datasets can train on ordinary CPUs. GPU acceleration is useful for much larger tensor workloads, not a prerequisite for every neural network.
CPU efficiency depends on contiguous memory, vectorized operations, avoiding repeated allocations in inner loops, reasonable batch sizes, and bounded memory. Measure runtime rather than assuming optimization improved speed.

## Verification
- All activations, losses, gradients and parameters remain finite.
- Loss decreases on a simple learnable problem under a suitable configuration.
- Finite-difference gradient checks pass within tolerance.
- Repeated seeded runs reproduce split and initialization.
- Holdout samples never contribute to gradient updates.
