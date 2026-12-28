#!/usr/bin/env python
# Created by "Thieu" at 15:45, 22/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from contextlib import contextmanager
from threading import RLock
import numpy as np
import torch
import torch.nn as nn
from waveletml.helpers import wavelet_funcs as wf
from waveletml.helpers.wavelet_layers import (
    WaveletWeightedLinearLayer,
    WaveletProductLayer,
    WaveletSummationLayer,
    WaveletExpansionLayer,
)

_INIT_LOCK = RLock()


@contextmanager
def seeded_initialization(seed):
    """Keep CPU layer initialization reproducible across concurrent WaveletML fits."""
    with _INIT_LOCK, torch.random.fork_rng(devices=[], enabled=seed is not None):
        if seed is not None:
            torch.random.default_generator.manual_seed(int(seed))
        yield


class BaseCustomWNN(nn.Module):
    """
    Base class for custom wavelet neural networks.
    This class is not meant to be used directly.
    """

    SUPPORTED_WAVELETS = ("morlet", "mexican_hat", "haar", "db1")
    SUPPORTED_ACTIVATIONS = [
        "ReLU",
        "Hardtanh",
        "ReLU6",
        "Sigmoid",
        "Hardsigmoid",
        "Tanh",
        "SiLU",
        "Mish",
        "Hardswish",
        "ELU",
        "CELU",
        "SELU",
        "GELU",
        "Hardshrink",
        "LeakyReLU",
        "LogSigmoid",
        "Softplus",
        "Softshrink",
        "PReLU",
        "Softsign",
        "Tanhshrink",
        "Softmin",
        "Softmax",
        "LogSoftmax",
    ]

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super(BaseCustomWNN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        if wavelet_fn not in self.SUPPORTED_WAVELETS:
            raise ValueError(f"Unknown wavelet_fn. Choose from {self.SUPPORTED_WAVELETS}")
        if act_output == "Identity":
            act_output = None

        # Determine activation for the output layer based on the task
        if act_output is None or act_output == "None":
            self.act_out = nn.Identity()
        elif act_output in ("Softmax", "Softmin", "LogSoftmax"):
            self.act_out = getattr(nn, act_output)(dim=1)
        elif act_output in self.SUPPORTED_ACTIVATIONS:
            self.act_out = getattr(nn.modules.activation, act_output)()
        else:
            raise ValueError(f"Unsupported output activation {act_output!r}.")

        self.wavelet_fn = getattr(wf, wavelet_fn)

    def forward(self, x):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def set_weights(self, solution):
        """
        Set network weights based on a given solution vector.

        Parameters:
            - solution (np.ndarray): A flat array of weights to set in the model.
        """
        if len(solution) != self.get_weights_size():
            raise ValueError("Wrong number of trainable weights.")
        with torch.no_grad():
            idx = 0
            for param in self.parameters():
                if not param.requires_grad:
                    continue
                param_size = param.numel()
                # Ensure dtype and device consistency
                param.copy_(
                    torch.tensor(
                        solution[idx : idx + param_size], dtype=param.dtype, device=param.device
                    ).view(param.shape)
                )
                idx += param_size

    def get_weights(self):
        """
        Retrieve network weights as a flattened array.

        Returns:
            - np.ndarray: Flattened array of the model's weights.
        """
        return np.concatenate(
            [param.data.cpu().numpy().flatten() for param in self.parameters() if param.requires_grad]
        )

    def get_weights_size(self):
        """
        Calculate the total number of trainable parameters in the model.

        Returns:
            - int: Total number of parameters.
        """
        return sum(param.numel() for param in self.parameters() if param.requires_grad)


class CustomWaveletWeightedLinearNetwork(BaseCustomWNN):
    """
    A custom wavelet neural network using a weighted linear layer.

    In this version, we calculate the sum of all inputs to each neuron (wx)
    Then we calculate z = (wx - b) / a, where wx is the weighted sum of inputs.
    Then we apply the wavelet function to the z value.
    The output layer is a standard linear layer. (weights and bias)

    Examples: The number of parameters for WNN(3, 5, 1) is:
    3 * 5 (weights) + 5 (centers) + 5 (scales) + 5 (weights at output layer) + 1 (bias ouput) = 3 * 5 + 5 + 5 + 5 + 1 = 31

    Attributes:
        wavelet_layer (WaveletWeightedLinearLayer): The wavelet-based weighted linear layer.
        output_layer (torch.nn.Linear): The standard linear output layer.

    Methods:
        forward(x): Performs the forward pass of the network.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        with seeded_initialization(seed):
            self.wavelet_layer = WaveletWeightedLinearLayer(input_dim, hidden_dim, self.wavelet_fn)
            self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Performs the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        h = self.wavelet_layer(x)
        out = self.output_layer(h)
        out = self.act_out(out)
        return out


class CustomWaveletProductNetwork(BaseCustomWNN):
    """
    A custom wavelet neural network using a product-based wavelet layer.
    This network computes the wavelet function for each input dimension, takes the product
    of the results for each hidden neuron, and passes the result through a standard linear output layer.

    In this version, we calculate the z value for each input dimension, then we apply
    the wavelet function to each z value. The output of each hidden neuron is the product
    of all wavelet functions from input to that hidden neuron.
    The output layer is a standard linear layer. (weights and bias).

    Examples: The number of parameters for WNN(3, 5, 1) is:
    5*3 (centers) + 5*3 (scales) + 5 (weights at output layer) + 1 (bias ouput) = 5*3 + 5*3 + 5 + 1 = 36

    Attributes:
        wavelet_layer (WaveletProductLayer): The wavelet-based product layer.
        output_layer (torch.nn.Linear): The standard linear output layer.

    Methods:
        forward(x): Performs the forward pass of the network.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        with seeded_initialization(seed):
            self.wavelet_layer = WaveletProductLayer(input_dim, hidden_dim, self.wavelet_fn)
            self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Performs the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        h = self.wavelet_layer(x)
        out = self.output_layer(h)
        out = self.act_out(out)
        return out


class CustomWaveletSummationNetwork(BaseCustomWNN):
    """
    A custom wavelet neural network using a summation-based wavelet layer.

    This network computes the wavelet function for each input dimension, takes the sum
    of the results for each hidden neuron, and passes the result through a standard linear output layer.

    In this version, we calculate the z value for each input dimension, then we apply
    the wavelet function to each z value. The output of each hidden neuron is the sum
    of all wavelet functions from input to that hidden neuron.
    The output layer is a standard linear layer. (weights and bias).

    The number of parameters for WNN(3, 5, 1) is:
    5*3 (centers) + 5*3 (scales) + 5 (weights at output layer) + 1 (bias ouput) = 5*3 + 5*3 + 5 + 1 = 36

    Attributes:
        wavelet_layer (WaveletSummationLayer): The wavelet-based summation layer.
        output_layer (torch.nn.Linear): The standard linear output layer.

    Methods:
        forward(x): Performs the forward pass of the network.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        with seeded_initialization(seed):
            self.wavelet_layer = WaveletSummationLayer(input_dim, hidden_dim, self.wavelet_fn)
            self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Performs the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        h = self.wavelet_layer(x)
        out = self.output_layer(h)
        out = self.act_out(out)
        return out


class CustomWaveletExpansionNetwork(BaseCustomWNN):
    """
    A custom wavelet neural network using a feature expansion-based wavelet layer.

    This network computes the wavelet function for each input dimension, expands the feature space,
    and passes the result through a standard linear output layer.

    In this version, we calculate the z value for each input dimension, then we apply
    the wavelet function to each z value. The output of each hidden neuron is forming a
    new feature space. Wavelet-based feature expansion.
    The output layer is a standard linear layer. (weights and bias).

    The number of parameters for WNN(3, 5, 1) is:
    5*3 (centers) + 5*3 (scales) + 3*5 (weights at output layer) + 1 (bias ouput) = 5*3 + 5*3 + 3*5 + 1 = 46

    Attributes:
        wavelet_layer (WaveletExpansionLayer): The wavelet-based feature expansion layer.
        output_layer (torch.nn.Linear): The standard linear output layer.

    Methods:
        forward(x): Performs the forward pass of the network.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        with seeded_initialization(seed):
            self.wavelet_layer = WaveletExpansionLayer(input_dim, hidden_dim, self.wavelet_fn)
            self.output_layer = nn.Linear(input_dim * hidden_dim, output_dim)

    def forward(self, x):
        """
        Performs the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        h = self.wavelet_layer(x)
        out = self.output_layer(h)
        out = self.act_out(out)
        return out


class CustomWaveletShortcutNetwork(BaseCustomWNN):
    """Combine multidimensional product wavelets with a direct linear input path.

    The output bias belongs to the wavelet readout. The shortcut has no bias.
    Both paths are summed before applying the output activation.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        with seeded_initialization(seed):
            self.wavelet_layer = WaveletProductLayer(input_dim, hidden_dim, self.wavelet_fn)
            self.output_layer = nn.Linear(hidden_dim, output_dim)
            self.shortcut = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x):
        return self.act_out(self.output_layer(self.wavelet_layer(x)) + self.shortcut(x))


class CustomWaveletDeepNetwork(BaseCustomWNN):
    """Stack trainable wavelet projections with independent translations and dilations.

    An integer creates two equal-width hidden layers. A sequence sets the width
    of every hidden layer. Input weights are scaled by inverse square root of
    fan-in to limit saturation of the localized activations at initialization.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, wavelet_fn="morlet", act_output=None, seed=None):
        super().__init__(input_dim, hidden_dim, output_dim, wavelet_fn, act_output, seed)
        widths = (hidden_dim,) * 2 if isinstance(hidden_dim, (int, np.integer)) else tuple(hidden_dim)
        if not widths or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in widths):
            raise ValueError("Provide positive hidden layer widths.")
        with seeded_initialization(seed), torch.no_grad():
            layers = []
            for width in widths:
                layer = WaveletWeightedLinearLayer(input_dim, width, self.wavelet_fn)
                layer.weights.div_(input_dim**0.5)
                layers.append(layer)
                input_dim = width
            self.hidden_layers = nn.Sequential(*layers)
            self.output_layer = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.act_out(self.output_layer(self.hidden_layers(x)))
