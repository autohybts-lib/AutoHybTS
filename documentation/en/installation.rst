Installation
============

AutoHybTS requires **Python 3.11** or newer.

Reproducing the article from the rc7 source tree
------------------------------------------------------------------

Run in a fresh Python 3.12 environment at the repository root.

.. code-block:: bash

   python -m pip install -r replication/jss/requirements.txt .
   python replication/jss/replicate.py

The runner needs network access to retrieve missing annual CSVs. It prints
the output directory and checks the results against the rc6 reference.
For the package API open ``replication/jss/API.html`` locally.

From PyPI
---------

The `1.0.0rc6 candidate is published on PyPI
<https://pypi.org/project/autohybts/1.0.0rc6/>`_. Install with the extras used in the
statistical-model and plotting examples:

.. code-block:: bash

   python -m pip install "autohybts[stats,plot]==1.0.0rc6"

To install only the core (NumPy, pandas and scikit-learn):

.. code-block:: bash

   python -m pip install "autohybts==1.0.0rc6"

These commands pin the candidate; ``--pre`` is not needed for an explicitly
requested prerelease version. To get the latest version including candidates,
use ``python -m pip install --upgrade --pre "autohybts[stats,plot]"``. Publication
on PyPI preserves its prerelease status; see :doc:`releasing`.

Check the installation:

.. code-block:: bash

   python -c "import autohybts; print(autohybts.__version__)"

Notebooks
---------

In a Jupyter cell, ``%pip`` installs into the current kernel's environment:

.. code-block:: ipython

   %pip install "autohybts[stats,plot,notebook]==1.0.0rc6"

Extras
------

Combine extras inside brackets and keep the version. For example:

.. code-block:: bash

   python -m pip install "autohybts[stats,plot,torch]==1.0.0rc6"

.. list-table::
   :header-rows: 1

   * - Extra
     - Purpose
   * - ``stats``
     - ARIMA, ETS and smoothing with statsmodels
   * - ``plot``
     - Plots with matplotlib
   * - ``notebook``
     - Kernel and execution of Jupyter tutorials (includes tqdm)
   * - ``progress``
     - Progress bars of the steps (``progress=True``, tqdm)
   * - ``torch`` / ``tensorflow``
     - Custom models using these frameworks
   * - ``boosting``
     - LightGBM, XGBoost and CatBoost
   * - ``nixtla-stats``
     - StatsForecast; requires pandas 2.x (see :doc:`user_guide/nixtla`)
   * - ``optuna``
     - Hyperparameter search with Optuna
   * - ``datasets``
     - Reading the M3 benchmark
   * - ``yaml``
     - PyYAML; reserved: no feature of this version depends on it

Development
-----------

To test code from the ``main`` branch before its next publication, install from
GitHub (requires Git):

.. code-block:: bash

   python -m pip install "autohybts[stats,plot] @ git+https://github.com/autohybts-lib/AutoHybTS.git"

To contribute from a local clone, use
``python -m pip install -e ".[dev,stats,notebook]"`` at the repository root.

References: `pip prereleases
<https://pip.pypa.io/en/stable/cli/pip_install/#pre-release-versions>`_ and
`IPython %pip command
<https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-pip>`_.
