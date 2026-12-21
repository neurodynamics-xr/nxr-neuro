"""nxr-neuro: measuring the spatiotemporal patterns of cortical activity from MEG/EEG.

The Python face of nxr-neuro: the pure functions over NumPy arrays (`nxr_neuro.compute`), the readers of the field's file formats (`nxr_neuro.io`), and every
command of the `nxr-neuro` command line as a function: `nxr-neuro <verb> <noun> --option VALUE` is `nxr_neuro.<verb>.<noun>(option=VALUE)` (dashes as underscores; the
verb `import` is `nxr_neuro.import_`, the option `--from` is `from_`), `nxr-neuro run` is `nxr_neuro.run`. Each calls the same C++ library as the command line; nothing
here is a second implementation.

    import nxr_neuro as nn
    freqs, psd, *_ = nn.compute.spectral.psd(x, sfreq=1000.0)
    nn.create.dataset(dataset="study/demo"); nn.create.subject(dataset="study/demo", name="sub-01")
    r = nn.run("psd", "study/demo", "sub-01", recording="rest", all=True)   # a pipeline on a subject: the command line's `run`
    psd = nn.read.statistic(dataset="study/demo", subject="sub-01", name="rest_psd_welch").arrays["values"]
"""

from importlib import metadata as _metadata

import sys as _sys

from . import compute, io, operations
from . import _commands
from ._commands import Handle, Result, open, run  # noqa: A004  (nxr_neuro.open: a handle on a dataset, for the commands)
from ._core import ApplyOverTime, Dataset, Eigenmodes, Field, Manifold, Operator, Subject, factor, open_dataset, product   # the classes
from ._core import derivation_id, made_id   # identity by derivation: the ids a recipe gives its made objects
from ._core import ChannelGrid, FactorGrid, GraphGrid, GridMode, GridOrder, JointCell, LatticeGrid, LineGrid, PointGrid, ProductGrid, SurfaceGrid, TreeGrid   # the grid of a manifold (Manifold.grid())
from ._core import ObjectFolder, open_object, open_object_folder, save_object   # object files: each of the four classes saved to and opened from a file of its own
from ._core import Filterbank   # a manifold's filterbank (Manifold.filterbank(), made or stored)
from .grid import InGridOrder   # the grid's order at the manifold: Manifold.to_grid / from_grid / in_grid_order
from .session import Loopback, Replica, Session, Transport   # the session: its state and the operations that change it; its copies kept identical
from ._core import StoredSelection, StoredSelection as Selection   # the class of a stored selection: `_core.Selection` is the selection VALUE (nxr_neuro.compute.selection)
from ._errors import (
    Ambiguous,
    AlreadyExists,
    CancelledError,
    Error,
    FormatError,
    InvalidArgumentError,
    IOError_,
    NoSuchRow,
    NotADatabaseError,
    NotConvergedError,
    NotFound,
    NotWritable,
    SchemaVersionError,
    UnsupportedError,
    WriterLockHeld,
)

# the verbs: nxr_neuro.create, .list, .show, .read, .add, .import_, .export, ... (one function a noun) and nxr_neuro.compile
_commands.install(_sys.modules[__name__])

def __getattr__(name):
    if name == "ops":   # deprecated alias of `compute`, for one release: warns when used
        import warnings

        warnings.warn("nxr_neuro.ops is deprecated: use nxr_neuro.compute (the same functions)", DeprecationWarning, stacklevel=2)
        return compute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


try:
    __version__ = _metadata.version("nxr-neuro")
except _metadata.PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0+unknown"

__all__ = [
    "io",
    "compute",
    "operations",
    *sorted({_commands.py_name(c[0]) for c in _commands.COMMANDS}),
    "run",
    "open",
    "Handle",
    "open_dataset",
    "save_object",
    "open_object",
    "open_object_folder",
    "ObjectFolder",
    "Dataset",
    "Subject",
    "Manifold",
    "Field",
    "Selection",
    "StoredSelection",
    "Eigenmodes",
    "Operator",
    "ApplyOverTime",
    "product",
    "factor",
    "derivation_id",
    "made_id",
    "GraphGrid",
    "GridMode",
    "GridOrder",
    "InGridOrder",
    "FactorGrid",
    "LatticeGrid",
    "LineGrid",
    "SurfaceGrid",
    "TreeGrid",
    "ChannelGrid",
    "PointGrid",
    "ProductGrid",
    "JointCell",
    "Filterbank",
    "Session",
    "Replica",
    "Transport",
    "Loopback",
    "Result",
    "Error",
    "FormatError",
    "UnsupportedError",
    "InvalidArgumentError",
    "IOError_",
    "NotConvergedError",
    "CancelledError",
    "WriterLockHeld",
    "NotWritable",
    "SchemaVersionError",
    "NotADatabaseError",
    "NoSuchRow",
    "Ambiguous",
    "AlreadyExists",
    "NotFound",
    "__version__",
]
