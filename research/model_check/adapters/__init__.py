"""057 model-check adapters: one module per model family, registered by name (contracts/adapter.md).
Importing this package registers every in-repo adapter."""

from research.model_check.adapters import nnpredict  # noqa: E402,F401
from research.model_check.adapters import example_ridge  # noqa: E402,F401
from research.model_check.adapters import nnnc  # noqa: E402,F401  (registers nnnc and nnmt)
from research.model_check.adapters import flh  # noqa: E402,F401  (058 harness cells)
