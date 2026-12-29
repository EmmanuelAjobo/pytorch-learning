# PyTorch Learning

Neural networks built and tested in PyTorch, with controlled experiments that show why each part matters.

## Highlight: what ReLU actually does

Two networks with the same data, starting weights, 151 parameters and 2,000 epochs. The only difference is ReLU between the layers.

![Decision boundaries without and with ReLU](classification/relu_vs_linear_boundary.png)

| Model | Test loss | Test accuracy | Mean test accuracy, 10 other seeds |
| --- | --- | --- | --- |
| No ReLU | 0.6947 | 46.0% | 46.0% |
| ReLU | 0.0230 | 99.5% | 99.7% |

Without a non-linearity, stacked linear layers collapse into one linear layer, so the model can only draw a straight line. The notebook is [03-relu-vs-linear.ipynb](classification/03-relu-vs-linear.ipynb).

## Highlight: a learning rate that fails late

The same linear model and data, trained at two learning rates. At 0.2 the loss is lower for more than 1,900 epochs, then it climbs to NaN.

![Training loss at learning rates 0.01 and 0.2](classification/learning_rate_blowup.png)

The notebook, [01_multiclass.ipynb](classification/01_multiclass.ipynb), also tests whether ReLU helps on four blobs. It makes no real difference there, because straight lines already separate them.

## Challenge: the same rings, no backprop, no ReLU

Someone on LinkedIn challenged me to split the two rings without backprop or ReLU. I tried two ways and both get 100% on the test set.

![Least squares on raw features and on squared features](project/challenge02_least_squares.png)

- [challenge01.ipynb](project/challenge01.ipynb): one threshold on the distance from the centre
- [challenge02.ipynb](project/challenge02.ipynb): least squares on x² and y²

### Round two: random waves

Then the rules got harder: sin or cos as the only activation, a random first layer that is never trained, data in batches with nothing kept from old ones, no kernel methods, and rings centred at (3, -2).

I used 100 fixed random directions, took the sin and cos of each, and solved for the last layer directly. It gets 100% on the test set, and did the same with 100 other random first layers. I never compute a kernel, but this is known as random Fourier features, which approximates the RBF kernel.

![Boundary learned from random sin and cos features](project/challenge03_random_waves.png)

- [challenge03.ipynb](project/challenge03.ipynb): random sin and cos features, solved from two running sums

## What is here

| Folder | Contents |
| --- | --- |
| [workflow/practice](workflow/practice) | The PyTorch workflow step by step: training loop, loss curves, saving and loading, device handling, `nn.Linear` |
| [workflow/capstone](workflow/capstone) | Linear regression built end to end, with its own README |
| [classification](classification) | Binary classification on two circles, first with linear layers only, then with ReLU, then a controlled comparison. Multi-class classification on four blobs |
| [project](project) | The two rings challenges, solved without backprop or ReLU |

## Progress

- [x] PyTorch workflow
- [x] Binary classification
- [x] Multi-class classification
- [ ] Computer vision
- [ ] Custom datasets

## Run it

```bash
pip install torch torchvision scikit-learn matplotlib numpy requests jupyter
jupyter notebook
```

Everything runs on a CPU.

## Credits

- The notebooks follow the [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/) course by Daniel Bourke. `classification/helper_functions.py` comes from his [pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning) repository (MIT License).
- The ReLU comparison notebook, the multi-class notebook, the challenge notebooks and this README were written with help from Claude.
