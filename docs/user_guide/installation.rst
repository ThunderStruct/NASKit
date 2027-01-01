Installation
============

NASKit requires Python 3.8 or higher and PyTorch.

From PyPI
---------

.. code-block:: bash

   pip install naskit-torch

The package is imported as ``naskit``. The ``naskit`` package on PyPI is an
unrelated library.

This installs the required dependencies: ``torch``, ``torchvision``,
``numpy``, ``scipy``, ``matplotlib``, ``networkx``, ``pandas``, ``Pillow`` and
``psutil``.

For GPU training, first install the PyTorch build that matches your hardware by
following the `PyTorch instructions <https://pytorch.org/get-started/locally/>`_.

Optional extras
---------------

.. code-block:: bash

   # NASBench-101 querying
   pip install "naskit-torch[nasbench]"

From source
-----------

To modify NASKit itself, install it in editable mode, along with the tools for
testing, linting and documentation:

.. code-block:: bash

   git clone https://github.com/ThunderStruct/NASKit.git
   cd NASKit
   pip install -e ".[dev]"

Check the installation
----------------------

.. code-block:: python

   from naskit import NASController, MacroSearchSpace, RandomSearch

   print('NASKit is installed')

Output location
---------------

Results are written under ``Config.BASE_PATH``, which defaults to
``./naskit/results/`` relative to the working directory:

.. code-block:: python

   from naskit.src.utilities.config import Config

   Config.BASE_PATH = './my_results/'
