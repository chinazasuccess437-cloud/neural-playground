# Neural Playground Knowledge Base

This knowledge base turns the supplied 18-page Neural Playground reference into modular material for retrieval and study. It covers the same twenty core topics: fundamentals; neurons; perceptrons/MLPs; activations; forward propagation; backpropagation; optimizers; learning rates/epochs/batches; losses; initialization; data splits; overfitting/underfitting; regularization; classification/regression; metrics; confusion matrices; numerical stability; reproducibility; CPU training; and XOR.

## Runtime boundary
These documents are static reference material. They do not train a model. The application performs actual forward passes, loss calculations, backpropagation, parameter updates and evaluation. Current app experiment: a small browser-based XOR classifier with two inputs, four tanh hidden units, one sigmoid output, binary cross-entropy, gradient descent, seeded data and a held-out split.

## Retrieval rules
Use `00-index.md` to map a concept to a topic file. Retrieve only the relevant section. Do not treat example values as live experiment results. Explain the app's current architecture accurately; do not claim arbitrary architecture editing or GPU training unless implemented.

## Files
- `01-network-foundations.md`: topics 1–4
- `02-forward-and-backward-computation.md`: topics 5–6
- `03-optimization-and-losses.md`: topics 7–10
- `04-generalization-and-evaluation.md`: topics 11–16
- `05-numerical-stability-cpu-and-reproducibility.md`: topics 17–19
- `06-xor-and-small-experiments.md`: topic 20
- `glossary.md`, `references.md`
