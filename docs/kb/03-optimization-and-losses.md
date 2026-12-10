# Optimization and Losses (Topics 7–10)

## 7. Gradient-descent variants
A gradient update is θ_(t+1)=θ_t-ηg_t.
- Full-batch gradient descent uses all training examples per update.
- Stochastic gradient descent uses one example per update.
- Mini-batch SGD uses a subset per update and is a common practical compromise.
- Momentum accumulates a velocity from past gradients to reduce oscillation.
- Adam tracks first and second gradient moments with bias correction and per-parameter adaptive scaling.

Adam equations: m_t=β1m_(t-1)+(1-β1)g_t; v_t=β2v_(t-1)+(1-β2)g_t²; bias-correct m̂_t=m_t/(1-β1^t), v̂_t=v_t/(1-β2^t); θ_t=θ_(t-1)-ηm̂_t/(√v̂_t+ε).

## 8. Learning rate, epochs and batch size
Learning rate η controls update magnitude. Too large can cause divergence or oscillation; too small can make learning very slow. An epoch is one complete pass through training data. Batch size is the number of examples used for one update. For N examples, updates per epoch are approximately ceil(N/B) if the final partial batch is retained.

## 9. Loss functions
- Mean squared error: MSE=(1/n)Σ(ŷ_i-y_i)²; common for regression.
- Binary cross-entropy: -[y log(p)+(1-y)log(1-p)] averaged over examples; common for binary classification.
- Categorical cross-entropy: -Σ_k y_k log(p_k) for one-hot or distribution targets with softmax probabilities.

Clip probabilities or use stable logit-based implementations to avoid log(0). Choose a loss that matches the task and output activation.

## 10. Weight initialization
Initializing every unit to identical weights preserves symmetry: units receive identical gradients and fail to learn distinct features. Small random initialization breaks symmetry.
- Xavier/Glorot scaling is designed for sigmoid/tanh-like activations, with variance related to fan-in and fan-out.
- He/Kaiming initialization uses a larger scale suited to ReLU-family activations.
Initialization is not a substitute for normalization, suitable architecture, or careful optimization.
