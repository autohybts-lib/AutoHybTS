Instalação
==========

Use Python 3.11 ou superior. Com o ambiente virtual ativo, execute o comando abaixo.

.. code-block:: bash

   pip install -U "autohybts[stats,plot]"

O comando instala ou atualiza o AutoHybTS pelo `PyPI <https://pypi.org/project/autohybts/>`_
com os modelos estatísticos (``stats``) e os gráficos (``plot``). A documentação
pode mostrar uma versão mais recente que a disponível no PyPI.

Para conferir a versão instalada, execute no Python o código abaixo.

.. code-block:: python

   import autohybts
   print(autohybts.__version__)

Recursos opcionais
------------------

Escolha os extras no mesmo comando. Para usar o Jupyter, acrescente ``notebook``
entre os colchetes. Para instalar apenas o núcleo, remova os colchetes e o
conteúdo entre eles. Se uma versão antiga do pip não encontrar a candidata,
acrescente ``--pre`` após ``-U``.

.. list-table::
   :header-rows: 1

   * - Extra
     - Uso
   * - ``stats``
     - ARIMA, ETS e suavização com statsmodels
   * - ``plot``
     - Gráficos com matplotlib
   * - ``notebook``
     - Kernel e execução dos tutoriais Jupyter (inclui o tqdm)
   * - ``progress``
     - Barras de progresso das etapas (``progress=True``, tqdm)
   * - ``torch`` / ``tensorflow``
     - Modelos próprios nesses frameworks
   * - ``boosting``
     - LightGBM, XGBoost e CatBoost
   * - ``nixtla-stats``
     - StatsForecast; requer pandas 2.x (veja :doc:`user_guide/nixtla`)
   * - ``optuna``
     - Busca de hiperparâmetros com Optuna
   * - ``datasets``
     - Leitura do benchmark M3
   * - ``yaml``
     - PyYAML; reservado: nenhum recurso desta versão depende dele
