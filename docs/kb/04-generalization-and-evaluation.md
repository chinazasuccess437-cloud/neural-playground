# Generalization and Evaluation (Topics 11–16)

## 11. Train, validation and test splits
Training data fit parameters; validation data guide model selection and hyperparameters; test data estimate final generalization after choices are complete. Never fit scalers, imputers, feature selectors or other learned preprocessing on test data. Split by time or group when observations are temporally or entity-related.

## 12. Overfitting and underfitting
Underfitting: the model cannot represent or learn the training pattern; both training and validation performance are poor. Overfitting: training performance improves while validation performance worsens or lags, indicating weak generalization. A learning curve plots loss/metric by epoch for training and validation.

## 13. Regularization
- L1 penalty: λΣ|w_i|; can encourage sparse weights.
- L2 penalty: λΣw_i²; discourages large weights.
- Dropout randomly masks activations during training; disabled at inference.
- Early stopping halts when validation performance stops improving.
Regularization strength must be tuned without repeatedly optimizing against the test set.

## 14. Classification and regression
Regression predicts continuous values; classification predicts discrete classes or class probabilities. Output activation and loss must match the task: linear output with regression loss; sigmoid/BCE for binary classification; softmax/categorical cross-entropy for mutually exclusive multi-class classification.

## 15. Evaluation metrics
For binary classification:
Accuracy=(TP+TN)/(TP+TN+FP+FN)
Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R).
Accuracy can be misleading with class imbalance. Precision emphasizes false-positive control; recall emphasizes missed-positive control. F1 balances precision and recall but ignores true negatives and depends on the chosen threshold.

## 16. Confusion matrices
A confusion matrix compares true classes with predicted classes. In binary classification: TP, TN, FP, FN. For multiclass, rows/columns must be labelled with a stated convention (true rows vs predicted rows). Zero denominators make some metrics undefined; report N/A rather than silently substituting zero.

The current playground's holdout metrics are educational metrics on a tiny synthetic XOR dataset. They do not establish real-world performance.
