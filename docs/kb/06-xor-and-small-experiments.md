# XOR and Small Synthetic Experiments (Topic 20)

## XOR definition
Inputs and targets:
(0,0)→0; (0,1)→1; (1,0)→1; (1,1)→0.
XOR is not linearly separable: no single linear boundary separates the two classes. A hidden layer with nonlinear activations enables an MLP to represent the pattern.

## Why it is useful
XOR is a compact smoke test for whether a network can represent a nonlinear decision boundary and whether gradients can update hidden and output layers. Other useful toy patterns include linearly separable points, concentric circles, and two-moons clusters.

## Training procedure
1. Define the four input pairs and labels.
2. Initialize a small MLP with a fixed seed.
3. Run forward propagation.
4. Compute binary cross-entropy.
5. Backpropagate gradients.
6. Update parameters using the selected optimizer.
7. Evaluate predictions after training.
8. Repeat across multiple seeds when diagnosing instability.

## Interpretation boundary
A successful XOR run verifies only a tiny synthetic task. It does not prove that the network can classify arbitrary images, text, sensor streams, or large real datasets. Report the actual seed, training configuration, loss and holdout behavior from the run; never substitute values from a worked example.

## Current application mapping
The current Neural Playground is an educational XOR classifier with two input features, four tanh hidden units and one sigmoid output. It trains in the browser using CPU-friendly numerical operations. The holdout partition is excluded from gradient updates and used for evaluation.
