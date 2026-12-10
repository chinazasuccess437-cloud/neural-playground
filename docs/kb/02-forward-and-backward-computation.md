# Forward and Backward Computation (Topics 5–6)

## 5. Forward propagation
Forward propagation evaluates layers in order. For batch X:
Z^(l) = A^(l-1)(W^(l))^T + b^(l), A^(l)=g^(l)(Z^(l)).
The implementation caches inputs and pre-activations needed for gradient calculations.

Example: X=[[1,2],[0,1]], W=[[0.5,-0.5]], b=[0], ReLU. Both rows produce z=-0.5 and activation 0.

Inference uses the same forward computation but does not update parameters. A forward pass alone is not training.

## 6. Backpropagation and chain rule
Backpropagation computes derivatives of scalar loss with respect to every parameter by applying the chain rule from output to input. For layer l:
δ^(l) = (δ^(l+1) W^(l+1)) ⊙ g'^(l)(Z^(l))
∂L/∂W^(l) = (δ^(l))^T A^(l-1), and ∂L/∂b^(l) is the sum of δ across examples (or its mean, depending on the loss convention).

The batch reduction convention must be consistent: if loss averages over B examples, gradients must include the corresponding 1/B factor. Mixing sum and mean conventions changes effective step size.

## Gradient verification
For a scalar parameter θ, approximate the derivative by central finite differences:
g_num ≈ [L(θ+ε)-L(θ-ε)]/(2ε).
Compare with the analytical gradient using a relative/absolute tolerance. Test a small number of parameters on a tiny deterministic dataset. Avoid ReLU's nondifferentiable point at zero for finite-difference checks.

## Common failures
- Wrong matrix transpose or batch axis.
- Missing activation derivative.
- Updating weights before all layer gradients are computed.
- Incorrect gradient averaging.
- Reusing stale forward caches after parameters change.
