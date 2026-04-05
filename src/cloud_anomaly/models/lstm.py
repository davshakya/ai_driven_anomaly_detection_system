from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloud_anomaly.config import LSTMConfig


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -20, 20)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(slots=True)
class _StepCache:
    z: np.ndarray
    f: np.ndarray
    i: np.ndarray
    g: np.ndarray
    o: np.ndarray
    c: np.ndarray
    h: np.ndarray
    c_prev: np.ndarray


class LSTMAnomalyDetector:
    def __init__(self, input_size: int, config: LSTMConfig | None = None) -> None:
        self.config = config or LSTMConfig()
        self.input_size = input_size
        self.hidden_size = self.config.hidden_size
        rng = np.random.default_rng(self.config.random_state)
        gate_size = self.hidden_size + self.input_size

        scale = 1.0 / np.sqrt(gate_size)
        self.W_f = rng.normal(0.0, scale, size=(self.hidden_size, gate_size))
        self.W_i = rng.normal(0.0, scale, size=(self.hidden_size, gate_size))
        self.W_g = rng.normal(0.0, scale, size=(self.hidden_size, gate_size))
        self.W_o = rng.normal(0.0, scale, size=(self.hidden_size, gate_size))
        self.b_f = np.zeros(self.hidden_size)
        self.b_i = np.zeros(self.hidden_size)
        self.b_g = np.zeros(self.hidden_size)
        self.b_o = np.zeros(self.hidden_size)
        self.W_y = rng.normal(0.0, scale, size=(self.input_size, self.hidden_size))
        self.b_y = np.zeros(self.input_size)

        self.center_: float | None = None
        self.scale_: float | None = None
        self.loss_history_: list[float] = []

    def _forward(self, sequence: np.ndarray) -> tuple[np.ndarray, list[_StepCache]]:
        h = np.zeros(self.hidden_size)
        c = np.zeros(self.hidden_size)
        caches: list[_StepCache] = []
        for x_t in sequence:
            z = np.concatenate([h, x_t])
            f = _sigmoid(self.W_f @ z + self.b_f)
            i = _sigmoid(self.W_i @ z + self.b_i)
            g = np.tanh(self.W_g @ z + self.b_g)
            o = _sigmoid(self.W_o @ z + self.b_o)
            c_prev = c
            c = f * c + i * g
            h = o * np.tanh(c)
            caches.append(_StepCache(z=z, f=f, i=i, g=g, o=o, c=c, h=h, c_prev=c_prev))
        prediction = self.W_y @ h + self.b_y
        return prediction, caches

    def _backward(
        self,
        caches: list[_StepCache],
        prediction: np.ndarray,
        target: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float]:
        grads = {
            "W_f": np.zeros_like(self.W_f),
            "W_i": np.zeros_like(self.W_i),
            "W_g": np.zeros_like(self.W_g),
            "W_o": np.zeros_like(self.W_o),
            "b_f": np.zeros_like(self.b_f),
            "b_i": np.zeros_like(self.b_i),
            "b_g": np.zeros_like(self.b_g),
            "b_o": np.zeros_like(self.b_o),
            "W_y": np.zeros_like(self.W_y),
            "b_y": np.zeros_like(self.b_y),
        }
        error = (prediction - target) / max(target.size, 1)
        loss = float(np.mean((prediction - target) ** 2))

        grads["W_y"] += np.outer(error, caches[-1].h)
        grads["b_y"] += error
        dh_next = self.W_y.T @ error
        dc_next = np.zeros(self.hidden_size)

        for cache in reversed(caches):
            tanh_c = np.tanh(cache.c)
            do = dh_next * tanh_c
            do_pre = do * cache.o * (1 - cache.o)

            dc = dh_next * cache.o * (1 - tanh_c**2) + dc_next
            df = dc * cache.c_prev
            di = dc * cache.g
            dg = dc * cache.i

            df_pre = df * cache.f * (1 - cache.f)
            di_pre = di * cache.i * (1 - cache.i)
            dg_pre = dg * (1 - cache.g**2)

            grads["W_f"] += np.outer(df_pre, cache.z)
            grads["W_i"] += np.outer(di_pre, cache.z)
            grads["W_g"] += np.outer(dg_pre, cache.z)
            grads["W_o"] += np.outer(do_pre, cache.z)
            grads["b_f"] += df_pre
            grads["b_i"] += di_pre
            grads["b_g"] += dg_pre
            grads["b_o"] += do_pre

            dz = (
                self.W_f.T @ df_pre
                + self.W_i.T @ di_pre
                + self.W_g.T @ dg_pre
                + self.W_o.T @ do_pre
            )
            dh_next = dz[: self.hidden_size]
            dc_next = dc * cache.f

        return grads, loss

    def _apply_gradients(self, grads: dict[str, np.ndarray]) -> None:
        clip = self.config.gradient_clip
        learning_rate = self.config.learning_rate
        for name, grad in grads.items():
            grad = np.clip(grad, -clip, clip)
            setattr(self, name, getattr(self, name) - learning_rate * grad)

    def fit(self, sequences: np.ndarray, targets: np.ndarray) -> "LSTMAnomalyDetector":
        order = np.arange(len(sequences))
        rng = np.random.default_rng(self.config.random_state)

        for _ in range(self.config.epochs):
            rng.shuffle(order)
            epoch_losses: list[float] = []
            for index in order:
                prediction, caches = self._forward(sequences[index])
                grads, loss = self._backward(caches, prediction, targets[index])
                self._apply_gradients(grads)
                epoch_losses.append(loss)
            self.loss_history_.append(float(np.mean(epoch_losses)))

        train_errors = self.reconstruction_errors(sequences, targets)
        self.center_ = float(np.median(train_errors))
        upper = float(np.quantile(train_errors, 1 - self.config.contamination))
        self.scale_ = max(upper - self.center_, 1e-6)
        return self

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        predictions = [self._forward(sequence)[0] for sequence in sequences]
        return np.asarray(predictions)

    def reconstruction_errors(self, sequences: np.ndarray, targets: np.ndarray) -> np.ndarray:
        predictions = self.predict(sequences)
        return np.mean(np.abs(predictions - targets), axis=1)

    def normalized_scores(self, sequences: np.ndarray, targets: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("LSTMAnomalyDetector must be fit before scoring.")
        errors = self.reconstruction_errors(sequences, targets)
        return np.clip((errors - self.center_) / self.scale_, 0.0, None)

