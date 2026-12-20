# Linear Regression from Scratch in PyTorch

A complete PyTorch workflow (data, model, training, evaluation, saving and loading) built end to end on noisy synthetic data, to recover a hidden linear rule from examples alone.

## The problem

I generated 100 points from a hidden rule, `y = 2.5x - 1.0`, then added Gaussian noise (standard deviation 0.05) so the data behaves like real measurements rather than a perfect line. The model never sees the rule. It has to learn the weight (2.5) and bias (-1.0) from the data.

## What I built

| Stage | Choice |
| --- | --- |
| Data | 100 points, x from 0 to 0.99, 80/20 train/test split |
| Model | `nn.Linear(in_features=1, out_features=1)` |
| Loss | Mean Absolute Error (`nn.L1Loss`) |
| Optimizer | Stochastic Gradient Descent, learning rate 0.1 |
| Training | 300 epochs, train and test loss recorded every 10 epochs |
| Hardware | Device-agnostic: runs on GPU when available, CPU otherwise |
| Reproducibility | `torch.manual_seed(42)` before data noise and model creation |

## Results

| Parameter | True value | Learned value | Error |
| --- | --- | --- | --- |
| Weight | 2.5 | 2.5159 | 0.016 |
| Bias | -1.0 | -1.0075 | 0.008 |

- Train and test loss both settle at about **0.03 to 0.04**, together, so the model generalises to unseen data.
- The loss cannot reach 0. With noise of standard deviation 0.05, the expected absolute error of the best possible line is about 0.04, which matches where the loss flattens.
- The saved model was reloaded into a fresh instance and verified: its predictions match the original exactly.

## An interesting finding: test loss rose before it fell

Early in training, test loss **increased** for about 20 epochs, then fell and flattened with the train loss. This was not overfitting (overfitting is a late, sustained rise while train loss keeps falling).

The cause: the bias receives a stronger gradient than the weight, so it moves faster. The line first dropped toward the training points before it had time to tilt, which pulled predictions at the right end (the test region) away from the test points. Once the weight caught up and steepened the line, test loss fell.

## Learning-rate experiment

| Learning rate | Final train loss | Final test loss | Weight | Bias |
| --- | --- | --- | --- | --- |
| 0.1 | ~0.04 | ~0.03 | 2.5159 | -1.0075 |
| 0.01 | ~0.34 | ~0.82 | 0.7835 | -0.2842 |
| 0.001 | ~0.80 | ~0.15 | 0.6460 | 0.5300 |

With 300 epochs, 0.1 converged; the smaller rates took steps too small to reach the target in time.

## What I learned

- Every PyTorch model follows the same loop: forward pass, loss, zero gradients, backward pass, optimizer step.
- Noise sets a floor on how low the loss can go.
- A loss curve's path matters as much as where it ends; an early bump is not the same as overfitting.
- Save the `state_dict`, not the whole model, and always verify a reload.

## Run it

```bash
pip install torch matplotlib
jupyter notebook workflow_capstone.ipynb
```
