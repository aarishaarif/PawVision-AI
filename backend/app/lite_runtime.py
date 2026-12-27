"""Small, serialized TensorFlow Lite inference wrapper.

The production image uses tflite-runtime rather than TensorFlow.  The lock is
intentional: one Render web worker is configured, and a TFLite Interpreter is
not safe to invoke concurrently from multiple requests.
"""

from pathlib import Path
from threading import Lock

import numpy as np


class LiteModel:
    def __init__(self, path: Path):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as exc:
                raise RuntimeError("Install tflite-runtime (or ai-edge-litert) to use TFLite models.") from exc

        self.path = path
        self.interpreter = Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"Unsupported TFLite model signature: {path}")
        self.input = inputs[0]
        self.output = outputs[0]
        self._lock = Lock()

    def __call__(self, batch: np.ndarray, training: bool = False) -> np.ndarray:
        del training
        values = np.asarray(batch, dtype=self.input["dtype"])
        with self._lock:
            self.interpreter.set_tensor(self.input["index"], values)
            self.interpreter.invoke()
            return np.array(self.interpreter.get_tensor(self.output["index"]), copy=True)
