# Development model comparison

This comparison uses `frh01` and `frh02` for training and `frh03` for
validation/model selection. These values are development results, not final
held-out test results. The selected checkpoints are frozen after this stage and
evaluated once on untouched `frh04` without retraining.

## Overall results

| Model checkpoint | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| LSTM epoch 30 | **76.50%** | 59.24% | **55.78%** | **76.50%** |
| LSTM epoch 9 (best loss) | 73.90% | **61.47%** | 55.42% | 75.49% |
| Random Forest | 51.42% | 25.39% | 25.71% | 48.12% |
| Transformer epoch 17 (best loss) | 49.10% | 36.67% | 30.36% | 54.12% |
| Transformer epoch 30 | 48.76% | 36.64% | 29.03% | 53.06% |

The selected development checkpoints are LSTM epoch 30 and Transformer epoch
17. Epoch 30 is selected for the LSTM because it improves accuracy by 2.60
percentage points and macro F1 by 0.36 points over the best-loss checkpoint.
The best-loss Transformer is selected because continuing to epoch 30 reduces
accuracy, macro F1, and weighted F1.

## Class-level findings

The selected LSTM is strong on barley (78.61% F1), wheat (92.43%), rapeseed
(94.58%), and corn (96.19%). Its largest supported-class weakness is the
permanent-versus-temporary meadow distinction: 46.93% of permanent meadows are
predicted as temporary meadows. Orchard F1 is 12.13%.

Sunflower and nuts each have only 10 validation parcels, so their individual
metrics are unstable and strongly affect macro averages. The selected LSTM
scores 0% F1 on sunflower and 9.52% on nuts.

The Random Forest performs best on corn (67.31% F1) and temporary meadows
(60.45%) but poorly on barley (12.08%), wheat (24.24%), orchards (0.29%),
sunflower (0%), and nuts (0%). The Transformer improves class balance over the
Random Forest but generalizes much worse than the LSTM.

## Frozen development choices

- Random Forest: 400 trees, maximum depth 20, minimum leaf size 2, balanced
  subsample class weights, padding-aware temporal band means.
- Transformer: 13 bands, embedding size 64, four heads, two layers, dropout
  0.1, development epoch 17.
- LSTM: bidirectional, hidden size 128, three layers, dropout 0.2, development
  epoch 30.
- Random seed: 42.

The epoch counts and hyperparameters above were fixed before `frh04` was
loaded for final evaluation.
