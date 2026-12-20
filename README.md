# PyTorch Learning

My PyTorch practice as I train to become a machine learning engineer. I follow the [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/) course, rewrite the ideas in my own notebooks, and run small experiments to check that I understand them.

## Highlight: what ReLU actually does

Two networks with the same data, starting weights, 151 parameters and 2,000 epochs. The only difference is ReLU between the layers.

![Decision boundaries without and with ReLU](classification/relu_vs_linear_boundary.png)

| Model | Test loss | Test accuracy | Mean test accuracy, 10 other seeds |
| --- | --- | --- | --- |
| No ReLU | 0.6947 | 46.0% | 46.0% |
| ReLU | 0.0230 | 99.5% | 99.7% |

Without a non-linearity, stacked linear layers collapse into one linear layer, so the model can only draw a straight line. The notebook is [03-relu-vs-linear.ipynb](classification/03-relu-vs-linear.ipynb).

## What is here

| Folder | Contents |
| --- | --- |
| [workflow/practice](workflow/practice) | The PyTorch workflow step by step: training loop, loss curves, saving and loading, device handling, `nn.Linear` |
| [workflow/capstone](workflow/capstone) | Linear regression built end to end, with its own README |
| [classification](classification) | Binary classification on two circles, first with linear layers only, then with ReLU, then a controlled comparison |

## Progress

- [x] PyTorch workflow
- [x] Binary classification
- [ ] Multi-class classification
- [ ] Computer vision
- [ ] Custom datasets

## Run it

```bash
pip install torch torchvision scikit-learn matplotlib numpy requests jupyter
jupyter notebook
```

Everything runs on a CPU.

## Credits

- The course is by Daniel Bourke. `classification/helper_functions.py` comes from his [pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) repository (MIT License).
- The ReLU comparison notebook and this README were written with help from Claude.
