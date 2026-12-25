Installation
============

Use Python 3.11 or later. Activate your virtual environment and run the following command.

.. code-block:: bash

   pip install -U "autohybts[stats,plot]"

This installs or updates AutoHybTS from `PyPI <https://pypi.org/project/autohybts/>`_
with statistical models (``stats``) and plotting tools (``plot``). The version
shown on this site may be newer than the package available on PyPI.

To check the installed version, run the following in Python.

.. code-block:: python

   import autohybts
   print(autohybts.__version__)

Optional features
-----------------

Choose extras in the same command. For Jupyter, add ``notebook`` inside the
brackets. For the core package alone, remove the brackets and their contents.
If an older pip cannot find a release candidate, add ``--pre`` after ``-U``.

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
