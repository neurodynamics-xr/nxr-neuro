# Golden environment

The Python environment in which nxr-neuro's golden generators (`*/test/golden/gen_*.py`) run. A generator imports an external reference (numpy, SciPy,
MNE-Python, NiBabel, ...) and writes the committed golden; the tests read the golden and never need Python.

    uv run --project tools/golden-env --directory <a neutral working directory> python <generator> ...

Run a generator from a working directory that holds no private path: some references (MNE-Python) record the working directory and the absolute path of
every file they write inside the files, and those files are committed.

The environment imports no other nxr package. A generator that needs one is not independent: re-reference it on a published method or an external library.
