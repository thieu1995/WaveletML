"""Mini-batch training of wavelet networks."""

from copy import deepcopy
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from waveletml.helpers.callbacks import BaseCallback, PrintLossCallback
from waveletml.models.base_model import BaseModel, WnnClassifierMixin, WnnRegressorMixin


class BaseGdWnnModel(BaseModel):
    """Train a network using a torch optimizer and optional validation callbacks.

    Set valid_rate=None to train on all supplied rows. The seed controls the
    validation split, parameter initialization and minibatch shuffling.
    Pass a network class or its exported name as wnn_type.
    """

    def __init__(
        self,
        size_hidden=10,
        wavelet_fn="morlet",
        act_output=None,
        epochs=1000,
        batch_size=16,
        optim="Adam",
        optim_params=None,
        valid_rate=0.1,
        seed=42,
        verbose=True,
        device=None,
        wnn_type=None,
        callbacks=None,
    ):
        self.size_hidden = size_hidden
        self.wavelet_fn = wavelet_fn
        self.act_output = act_output
        self.epochs = epochs
        self.batch_size = batch_size
        self.optim = optim
        self.optim_params = optim_params
        self.valid_rate = valid_rate
        self.seed = seed
        self.verbose = verbose
        self.device = device
        self.wnn_type = wnn_type
        self.callbacks = callbacks

    @property
    def criterion(self):
        return self.criterion_

    @property
    def valid_mode(self):
        return self.valid_mode_

    def _tensors(self, X, y):
        dtype = torch.float32 if self._classification or self.device_.type == "mps" else torch.float64
        X = torch.tensor(X, device=self.device_, dtype=dtype)
        if self.task_ == "classification":
            return X, torch.tensor(y, device=self.device_, dtype=torch.long)
        return X, torch.tensor(y, device=self.device_, dtype=dtype).reshape(-1, self.size_output_)

    def fit(self, X, y):
        """Train from scratch and store epoch averages in loss_train and ``loss_valid_``."""
        X, y = self._prepare(X, y)
        if self.epochs < 1:
            raise ValueError("epochs must be positive.")
        self.device_ = torch.device("cuda" if self.device == "gpu" else self.device or "cpu")
        if self.device_.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("GPU is not available. Please set device to 'cpu'.")
        self.valid_mode_ = self.valid_rate is not None
        self.loss_valid_ = []
        validation = None
        if self.valid_mode_:
            if not 0 < self.valid_rate < 1:
                raise ValueError("Validation rate must be between 0 and 1.")
            X, Xv, y, yv = train_test_split(
                X,
                y,
                test_size=self.valid_rate,
                random_state=self.seed,
                stratify=y if self._classification else None,
            )
            validation = self._tensors(Xv, yv)

        self.callbacks_ = list(deepcopy(self.callbacks or []))
        if not all(isinstance(cb, BaseCallback) for cb in self.callbacks_):
            raise ValueError("Expected BaseCallback instances.")
        if self.verbose and not any(isinstance(cb, PrintLossCallback) for cb in self.callbacks_):
            self.callbacks_.append(PrintLossCallback())
        self.criterion_ = nn.MSELoss()
        if self._classification:
            self.criterion_ = nn.BCEWithLogitsLoss() if self.size_output_ == 1 else nn.CrossEntropyLoss()
        train = self._tensors(X, y)
        self.network_ = self._initialize_network(train, validation).to(self.device_)
        self.optimizer_ = getattr(torch.optim, self.optim)(
            self.network_.parameters(), **(self.optim_params or {})
        )
        generator = None if self.seed is None else torch.Generator().manual_seed(int(self.seed))
        loader = DataLoader(
            TensorDataset(*train), batch_size=self.batch_size, shuffle=True, generator=generator
        )
        self._train(loader, validation)
        self.network_.eval()
        self._fitted = True
        return self

    def _initialize_network(self, train, validation):
        """Build the network after splitting the data and before creating the optimizer."""
        return self._new_network()

    def _train(self, loader, validation):
        for cb in self.callbacks_:
            cb.on_train_begin()
        for epoch in range(self.epochs):
            for cb in self.callbacks_:
                cb.on_epoch_begin(epoch)
            self.network_.train()
            total = 0.0
            for i, (xb, yb) in enumerate(loader):
                for cb in self.callbacks_:
                    cb.on_batch_begin(i)
                self.optimizer_.zero_grad()
                loss = self.criterion_(self.network_(xb), yb)
                loss.backward()
                self.optimizer_.step()
                total += loss.item() * len(xb)
                for cb in self.callbacks_:
                    cb.on_batch_end(i)
            self.loss_train_.append(total / len(loader.dataset))
            val_loss = None
            if validation is not None:
                self.network_.eval()
                with torch.no_grad():
                    val_loss = self.criterion_(self.network_(validation[0]), validation[1]).item()
                self.loss_valid_.append(val_loss)
            logs = {
                "loss": self.loss_train_[-1],
                "val_loss": val_loss,
                "model_state_dict": self.network_.state_dict(),
            }
            for cb in self.callbacks_:
                cb.on_epoch_end(epoch, logs=logs)
            if any(getattr(cb, "stop_training", False) for cb in self.callbacks_):
                break
        for cb in self.callbacks_:
            cb.on_train_end()


class GdWnnClassifier(WnnClassifierMixin, BaseGdWnnModel):
    """Wavelet classifier using binary or multiclass cross entropy on logits."""


class GdWnnRegressor(WnnRegressorMixin, BaseGdWnnModel):
    """Single or multi-output wavelet regressor trained with mean squared error."""
