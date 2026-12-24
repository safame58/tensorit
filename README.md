<p align="center">
  <img src="tensorit-banner.gif" alt="TensorIt: neural network compression with tensor networks" width="100%">
</p>

# TensorIt

TensorIt is a library for creating tensorized neural networks.


## Current Features
- Creates an MPO (Matrix Product Operators) network.
- Creates an MPO layer given a weight matrix.
- Flexible tensor network architecture through controlling the number of tensors and bond dimensions.
- Trains a tensorized neural network on mnist and tests it.
- Layerwise training of the tensorized neural network.

## Upcoming features (short and mid term):
- Add GPU support.
- Initialize tensors directly for more efficiency when training from scratch.
- Bond dimension inflating.
- Tucker layers support for CNNs.
- Tensorization of pretrained neural networks.
- knowledge distillation support.
- Forward pass acceleration for tensorized neural networks.

## Upcoming features (Long-term):
- Tensorization of local activations.


## Installation

```bash
pip install git+https://github.com/safame58/tensorit.git
```

## Usage:

To run the examples or change the code, install it from a clone instead:

```bash
git clone https://github.com/safame58/tensorit.git
cd tensorit
python examples/tnn_train_mnist.py
```


## License
MIT License








