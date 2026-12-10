# Network Foundations (Topics 1–4)

## 1. Neural-network fundamentals
A feed-forward neural network is a parameterized function f_θ(x) mapping an input vector to an output. Parameters θ consist mainly of weight matrices and bias vectors. Learning adjusts these parameters to minimize a loss over training examples. A network is a composition of layer transformations:
h^(l) = g^(l)(W^(l)h^(l-1) + b^(l)), with h^(0)=x.

A neural network is not automatically intelligent or reliable: its behavior depends on data, architecture, objective, optimization, and evaluation. It can learn correlations that do not generalize.

## 2. Artificial neurons, weights and biases
For input x ∈ R^d, one neuron computes z = Σ_i w_i x_i + b and output a = σ(z). Each weight controls the contribution of one input; the bias shifts the activation independently of input magnitude. If the bias is omitted, the decision boundary is constrained to pass through the origin.

Example: x=[0.5,-1.2], w=[1.4,0.8], b=0.2 gives z=0.7-0.96+0.2=-0.06. ReLU(z)=0.

## 3. Perceptrons and multilayer perceptrons
A classical perceptron applies a threshold to a weighted sum and can separate linearly separable classes. A multilayer perceptron (MLP) stacks affine transformations with nonlinear activations. Nonlinearity matters: a stack of linear layers without nonlinear activations is equivalent to one linear transformation.

An MLP can approximate broad classes of continuous functions under suitable conditions, but this is not a guarantee that a finite model trained on limited data will learn a useful function.

## 4. Activation functions
- ReLU: max(0,z). Cheap and non-saturating for positive z; zero gradient for negative z.
- Sigmoid: 1/(1+e^-z). Maps to (0,1), useful for binary probability output; saturates at extreme magnitudes.
- Tanh: (e^z-e^-z)/(e^z+e^-z). Maps to (-1,1), zero-centred; also saturates.
- Softmax: p_i = exp(z_i)/Σ_j exp(z_j). Converts class logits to probabilities summing to one.

For numerical stability compute softmax using exp(z_i - max(z)). Softmax is applied across classes for each example, not across the batch.

## Shape discipline
For a dense layer with d_in inputs and d_out units, W has shape [d_out,d_in], b has shape [d_out], and a batch X commonly has shape [batch,d_in]. Explicit shape checks prevent silent transposition errors.
