Hybrid system strategies
========================

Each candidate has a **short name** that describes its structure (``arima-mlp``) and a
full label with the configuration (window, alpha, residual source). The source papers
of each strategy are in :doc:`../references`.

==========================  ================================  ============================================
Strategy                    Name                              Idea
==========================  ================================  ============================================
``standalone``              ``arima``                         one model
``residual_additive``       ``arima-mlp``                     ``ŷ = b + α·r̂``: the corrector forecasts
                                                              the error
``residual_multistage``     ``arima-mlp-linear``              each stage corrects the previous one's error
``decomposition``           ``ma(linear-mlp)``                base on the smooth part, corrector on the
                                                              volatile one
``fixed_combination``       ``comb(arima,knn)``               weighted mean of bases
``residual_combination``    ``arima-comb(mlp,knn)``           base + weighted mean of correctors
``dynamic_selection``       ``dref(arima-mlp,knn)``           picks the corrector at each step (B only)
``ensemble``                ``inverse_mse[arima,knn]``        ensemble of complete candidates
``residual_composite``      ``(equal[arima,knn])-mlp``        corrector on top of an ensemble
==========================  ================================  ============================================


Formulation
-----------

All structures reuse the base predictor :math:`b_\theta`, the residual corrector
:math:`g_\phi` and the correction scale :math:`\alpha`. At origin :math:`o` and horizon
:math:`h`, :math:`\mathcal H_o` is the history and :math:`\mathcal R_o` the admissible
residuals of the base, built by the configured residual source.

Single-stage residual correction (``residual_additive``), the hybrid of Zhang (2003)
when :math:`\alpha=1` and the components are ARIMA and a neural network:

.. math::

   \hat y_{o+h\mid o} = b_\theta(\mathcal H_o,h) + \alpha\, g_\phi(\mathcal R_o,h).

Multistage correction (``residual_multistage``), up to three stages (the search tries
up to ``max_stages=2`` by default); stage :math:`k` corrects the error of the whole
stage :math:`k-1` model, with residuals from the same source unless ``stage_params``
says otherwise:

.. math::

   \hat y^{(k)}_{o+h\mid o} = \hat y^{(k-1)}_{o+h\mid o}
   + \alpha_k\, g_{\phi_k}\bigl(\mathcal R^{(k-1)}_o,h\bigr),\qquad
   \hat y^{(0)}_{o+h\mid o} = b_\theta(\mathcal H_o,h).

Decomposition (``decomposition``): :math:`y_t=s_t+v_t`; the base forecasts the smooth
part and the corrector the volatile part,

.. math::

   \hat y_{o+h\mid o} = b_\theta(\mathcal S_o,h) + g_\phi(\mathcal V_o,h),\qquad
   s_t = \frac{1}{w_s}\sum_{i=0}^{w_s-1} y_{t-i}.

The causal moving average uses past values only; :math:`w_s` is chosen on the training
data so that the kurtosis of :math:`v_t` is closest to 3 (``method="ma"``). Robust STL
(``method="stl"``) is fitted once on the training data and is available in variant A
only.

Fixed combination of bases (``fixed_combination``) and combination of correctors
(``residual_combination``):

.. math::

   \hat y_{o+h\mid o} = \sum_{j=1}^{J} \omega_j\, b_{\theta_j}(\mathcal H_o,h),
   \qquad
   \hat y_{o+h\mid o} = b_\theta(\mathcal H_o,h)
   + \alpha \sum_{j=1}^{J} \omega_j\, g_{\phi_j}(\mathcal R_o,h).

Weights are fixed at fit time: ``equal`` gives :math:`1/J`; ``inverse_mse`` gives
:math:`\omega_j\propto 1/\mathrm{MSE}_j`, the mean squared one-step error of member
:math:`j` on the end of the training data, forecast by a fit on the observations
before it.

Ensemble (``ensemble``) of complete candidates (single models, hybrids or other
ensembles, up to three levels):

.. math::

   \hat y_{o+h\mid o} = A\bigl(\hat y^{(1)}_{o+h\mid o},\ldots,
   \hat y^{(L)}_{o+h\mid o}\bigr),

with :math:`A` the mean, the median, a trimmed mean, inverse-MSE weights, or NNLS
weights shrunk towards equal weights, :math:`\omega=(1-\lambda)\,\omega^{\mathrm{NNLS}}
+\lambda/L`, :math:`\lambda=0.5` by default. A residual corrector can be fitted on top of
an ensemble (``residual_composite``).

Dynamic selection (``dynamic_selection``, variant B, one step only):

.. math::

   \hat y_{o+1\mid o} = b_\theta(\mathcal H_o,1) + g_{\phi_{j_o}}(\mathcal R_o,1),
   \qquad
   j_o = \operatorname*{arg\,min}_{j\in\{0,\ldots,J\}}
   \frac{1}{k}\sum_{n\in N_k(o)} \bigl|e^{(j)}_n\bigr|,

where :math:`g_{\phi_0}\equiv 0` (no correction), :math:`N_k(o)` are the :math:`k`
past situations whose recent residuals are closest to those before :math:`o`, and
:math:`e^{(j)}_n` is the one-step error of corrector :math:`j` in situation :math:`n`.
There is no scale :math:`\alpha`. The ``local`` method replaces the choice by a kernel
ridge regression fitted on the neighbours.

Which ``include`` adds each structure
-------------------------------------

==========================  =====================  =====================
Structure                   ``include``            Search stage
==========================  =====================  =====================
single model                ``"standalone"``       S0
residual correction         ``"residual"``         S2, S3
multistage                  ``"multistage"``       S3 (extra stages)
decomposition               ``"decomposition"``    S4
combination of bases        ``"combination"``      S4
combination of correctors   ``"combination"``      S4
ensemble                    ``"ensemble"``         S4
dynamic selection           ``"dynamic"``          S4 (variant B)
==========================  =====================  =====================

The default search (``"standalone"``, ``"residual"``) runs S0 to S3. One finalist per
family reaches selection, so ``"combination"`` contributes a single finalist, either a
combination of bases or a combination of correctors. Multistage candidates compete
inside the ``residual`` family.

Supported combinations
----------------------

This table summarizes ``CandidateSpec`` contracts and the capabilities shown by
``exp.models()``. Combinations still depend on the base, corrector, horizon and
history; a row does not guarantee that every registered model supports it.
Panels use local fits and separate origins for each series.

.. list-table::
   :header-rows: 1

   * - Strategy
     - Variant
     - Local panel
     - Covariates
     - Residual source
   * - ``standalone``
     - A/B
     - Yes
     - Base with ``accepts_exog``
     - Not applicable
   * - ``residual_additive`` / ``residual_multistage``
     - A/B
     - Yes
     - Base with ``accepts_exog``
     - Historical one-step, multi-step or ``in_sample``; with X, one-step only
   * - ``decomposition``
     - A/B for MA; A for STL
     - Yes
     - No
     - Smooth/volatile components
   * - ``fixed_combination``
     - A/B
     - Yes
     - No
     - Not applicable
   * - ``residual_combination``
     - A/B
     - Yes
     - No
     - Historical one-step, multi-step or ``in_sample``
   * - ``dynamic_selection``
     - B
     - Yes
     - No
     - Historical one-step, multi-step or ``in_sample``
   * - ``ensemble`` / ``residual_composite``
     - A/B, depending on components
     - Yes
     - No
     - Component sources; composite correction also declares its source

``in_sample`` requires base fitted values and is experimental; it is not equivalent
to out-of-sample residuals. Sequence correctors have additional restrictions in
:doc:`models`. Covariate availability follows :doc:`exogenous`; residual origins
and tails are described in :doc:`temporal_validation`.

Additive correction
-------------------

The base model ``b`` is fitted; the residuals ``e = y - b`` are generated inside the
training data by the configured source; the corrector learns ``e[t]`` from the last
``w`` entries. In variant A (multi-step), the corrector window is fed with its own
**predicted** residuals after the origin — never with residuals observed in the future.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", window=7, alpha=1.0,
                     residual_source="historical_oof_1step")

Multiple stages
---------------

Stage *k* is a residual hybrid whose base is stage *k−1*; the target of stage *k* is
the error of the whole previous model, generated inside the training data. Up to 3
stages.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", extra_stages=["linear"])

By default, extra stages repeat the window, alpha and residual source of the first one.
``stage_params`` changes that per stage; in the search,
``AutoHybridExperiment(stage_params="per_stage")`` also varies the window and alpha of
the extra stage during refinement.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", extra_stages=["linear"],
                     stage_params=[{"window_size": 28, "alpha": 0.5}])

Decomposition
-------------

``y = s + v``. The base forecasts the smooth part ``s`` and the corrector the volatile
part ``v``.

``ma``
   **causal** moving average (``s[t]`` uses ``y`` up to ``t``), with the window chosen
   by the kurtosis of the volatile part closest to 3, computed on the training data
   only. Recomputed causally on any context: valid in variants A and B.
``stl``
   robust STL fitted on the training data only; variant A only.

.. code-block:: python

   exp.create_decomposition("linear", "mlp", method="ma")       # window by kurtosis
   exp.create_decomposition("linear", "mlp", method="ma", ma_window=14)
   exp.create_decomposition("linear", "mlp", method="stl")

Fixed combination
-----------------

Bases combined with weights fixed at fitting time: ``equal`` or ``inverse_mse``
(inverse of the one-step out-of-sample error, measured on the training data itself).

.. code-block:: python

   exp.create_combination(["arima", "knn"], weights="inverse_mse")

Corrector combination: several correctors on the same residual,
``ŷ = b + α·Σ wⱼ r̂ⱼ``. With ``inverse_mse``, the weights come from each corrector's
error on the last rows of its own training data, fitted on the earlier ones.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", combine_correctors=["knn", "linear"],
                     combination_weights="inverse_mse")

Dynamic selection (variant B only)
----------------------------------

A pool of correctors (plus the option of **not correcting**). At each step, the
residuals right before the origin are compared with a library of past situations (the
DSEL, made of one-step **out-of-sample** errors on a tail of the training data, never on
the scoring window) and the ``k`` most similar neighbours decide:

``dref``
   uses the corrector with the lowest error on those neighbours — or none.
``local``
   fits a small Kernel Ridge on the neighbours, from (base forecast, correction) to the
   observed value, for that step only.

In the search, the grid is the legacy one (Silva et al., 2020): ``k ∈ {10, 5, 20}``,
``lag ∈ {7, 14}`` and, for ``local``, ``local_alpha ∈ {1, 0.1}`` (the kernel ridge regularization, not the
correction scale :math:`\alpha`: dynamic selection adds the chosen correction unscaled); the default values come
first.

Without an observation between steps there is nothing to select: in variant A the
strategy is refused.

.. code-block:: python

   exp = AutoHybridExperiment(fh=7, variant="B").fit(y)
   result = exp.compare_models(include=("standalone", "residual", "dynamic"))

In the search
-------------

.. code-block:: python

   result = exp.compare_models(
       include=("standalone", "residual", "multistage", "decomposition", "combination")
   )

``include`` accepts ``"standalone"`` (required), ``"residual"`` (with it, the default),
``"multistage"``, ``"decomposition"``, ``"combination"``, ``"ensemble"``
(:doc:`ensembles`) and ``"dynamic"`` (variant B only). ``"multistage"`` and
``"dynamic"`` build on the residual structures and require ``"residual"``.

The search stages (S0–S4), the budget, the wall-clock deadline and the ledger are in
:doc:`search_space`.

.. seealso::

   Tutorials: :doc:`../tutorials/notebooks/02_hybrid_selection`, :doc:`../tutorials/notebooks/08_advanced_families_and_tuning`, :doc:`../tutorials/notebooks/23_zhang_series`.
