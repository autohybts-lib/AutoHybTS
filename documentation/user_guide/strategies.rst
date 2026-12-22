Estratégias de sistemas híbridos
================================

Cada candidata tem um **nome curto** que descreve a estrutura (``arima-mlp``) e um
rótulo completo com a configuração (janela, alfa, fonte de resíduos). Os artigos de
origem de cada estratégia estão em :doc:`../references`.

==========================  ================================  ============================================
Estratégia                  Nome                              Ideia
==========================  ================================  ============================================
``standalone``              ``arima``                         um modelo
``residual_additive``       ``arima-mlp``                     ``ŷ = b + α·r̂``: o corretor prevê o erro
``residual_multistage``     ``arima-mlp-linear``              cada estágio corrige o erro do anterior
``decomposition``           ``ma(linear-mlp)``                base na parte suave, corretor na volátil
``fixed_combination``       ``comb(arima,knn)``               média ponderada de bases
``residual_combination``    ``arima-comb(mlp,knn)``           base + média ponderada de corretores
``dynamic_selection``       ``dref(arima-mlp,knn)``           escolhe o corretor a cada passo (só B)
``ensemble``                ``inverse_mse[arima,knn]``        comitê de candidatas completas
``residual_composite``      ``(equal[arima,knn])-mlp``        corretor sobre um comitê
==========================  ================================  ============================================


Formulação
----------

Todas as estruturas reaproveitam o preditor base :math:`b_\theta`, o corretor de
resíduos :math:`g_\phi` e a escala da correção :math:`\alpha`. Na origem :math:`o` e no
horizonte :math:`h`, :math:`\mathcal H_o` é o histórico e :math:`\mathcal R_o` os
resíduos admissíveis da base, construídos pela fonte de resíduos configurada.

Correção residual de um estágio (``residual_additive``), o híbrido de Zhang (2003)
quando :math:`\alpha=1` e os componentes são ARIMA e rede neural:

.. math::

   \hat y_{o+h\mid o} = b_\theta(\mathcal H_o,h) + \alpha\, g_\phi(\mathcal R_o,h).

Correção em múltiplos estágios (``residual_multistage``), até três estágios (a busca
tenta até ``max_stages=2`` por padrão); o estágio :math:`k` corrige o erro de todo o
modelo do estágio :math:`k-1`, com resíduos da mesma fonte, salvo ``stage_params``:

.. math::

   \hat y^{(k)}_{o+h\mid o} = \hat y^{(k-1)}_{o+h\mid o}
   + \alpha_k\, g_{\phi_k}\bigl(\mathcal R^{(k-1)}_o,h\bigr),\qquad
   \hat y^{(0)}_{o+h\mid o} = b_\theta(\mathcal H_o,h).

Decomposição (``decomposition``): :math:`y_t=s_t+v_t`; a base prevê a parte suave e o
corretor a parte volátil,

.. math::

   \hat y_{o+h\mid o} = b_\theta(\mathcal S_o,h) + g_\phi(\mathcal V_o,h),\qquad
   s_t = \frac{1}{w_s}\sum_{i=0}^{w_s-1} y_{t-i}.

A média móvel causal usa apenas valores passados; :math:`w_s` é escolhida nos dados de
treino para que a curtose de :math:`v_t` fique mais próxima de 3 (``method="ma"``). A
STL robusta (``method="stl"``) é ajustada uma vez no treino e só existe na Variante A.

Combinação fixa de bases (``fixed_combination``) e combinação de corretores
(``residual_combination``):

.. math::

   \hat y_{o+h\mid o} = \sum_{j=1}^{J} \omega_j\, b_{\theta_j}(\mathcal H_o,h),
   \qquad
   \hat y_{o+h\mid o} = b_\theta(\mathcal H_o,h)
   + \alpha \sum_{j=1}^{J} \omega_j\, g_{\phi_j}(\mathcal R_o,h).

Os pesos são fixados no ajuste: ``equal`` dá :math:`1/J`; ``inverse_mse`` dá
:math:`\omega_j\propto 1/\mathrm{MSE}_j`, o erro quadrático médio de um passo do membro
:math:`j` no fim dos dados de treino, previsto por um ajuste nas observações anteriores.

Comitê (``ensemble``) de candidatos completos (modelos individuais, híbridos ou outros
comitês, até três níveis):

.. math::

   \hat y_{o+h\mid o} = A\bigl(\hat y^{(1)}_{o+h\mid o},\ldots,
   \hat y^{(L)}_{o+h\mid o}\bigr),

em que :math:`A` é a média, a mediana, uma média aparada, pesos pelo inverso do MSE ou
pesos NNLS encolhidos em direção a pesos iguais,
:math:`\omega=(1-\lambda)\,\omega^{\mathrm{NNLS}}+\lambda/L`, com :math:`\lambda=0.5`
por padrão. Um corretor de resíduos pode ser ajustado sobre um comitê
(``residual_composite``).

Seleção dinâmica (``dynamic_selection``, Variante B, apenas um passo):

.. math::

   \hat y_{o+1\mid o} = b_\theta(\mathcal H_o,1) + g_{\phi_{j_o}}(\mathcal R_o,1),
   \qquad
   j_o = \operatorname*{arg\,min}_{j\in\{0,\ldots,J\}}
   \frac{1}{k}\sum_{n\in N_k(o)} \bigl|e^{(j)}_n\bigr|,

em que :math:`g_{\phi_0}\equiv 0` (sem correção), :math:`N_k(o)` são as :math:`k`
situações passadas cujos resíduos recentes mais se aproximam dos anteriores a :math:`o`
e :math:`e^{(j)}_n` é o erro de um passo do corretor :math:`j` na situação :math:`n`.
Não há escala :math:`\alpha`. O método ``local`` troca a escolha por uma regressão ridge
com núcleo ajustada nos vizinhos.

Qual ``include`` acrescenta cada estrutura
------------------------------------------

==========================  =====================  =====================
Estrutura                   ``include``            Estágio da busca
==========================  =====================  =====================
modelo individual           ``"standalone"``       S0
correção residual           ``"residual"``         S2, S3
múltiplos estágios          ``"multistage"``       S3 (estágios extras)
decomposição                ``"decomposition"``    S4
combinação de bases         ``"combination"``      S4
combinação de corretores    ``"combination"``      S4
comitê                      ``"ensemble"``         S4
seleção dinâmica            ``"dynamic"``          S4 (Variante B)
==========================  =====================  =====================

A busca padrão (``"standalone"``, ``"residual"``) roda de S0 a S3. Um finalista por
família chega à seleção, então ``"combination"`` contribui com um único finalista, seja
uma combinação de bases, seja de corretores. As candidatas em múltiplos estágios
disputam dentro da família ``residual``.

Combinações suportadas
----------------------

A tabela resume os contratos de ``CandidateSpec`` e das capacidades consultadas em
``exp.models()``. As combinações continuam sujeitas ao modelo-base, ao corretor,
ao horizonte e ao histórico; uma linha não garante que todo modelo registrado
possa executá-la. Painéis usam ajustes locais e origens próprias por série.

.. list-table::
   :header-rows: 1

   * - Estratégia
     - Variante
     - Painel local
     - Covariáveis
     - Fonte residual
   * - ``standalone``
     - A/B
     - Sim
     - Base com ``accepts_exog``
     - Não se aplica
   * - ``residual_additive`` / ``residual_multistage``
     - A/B
     - Sim
     - Base com ``accepts_exog``
     - Histórica de um passo, multipasso ou ``in_sample``; com X, só um passo
   * - ``decomposition``
     - A/B para MA; A para STL
     - Sim
     - Não
     - Componentes suave/volátil
   * - ``fixed_combination``
     - A/B
     - Sim
     - Não
     - Não se aplica
   * - ``residual_combination``
     - A/B
     - Sim
     - Não
     - Histórica de um passo, multipasso ou ``in_sample``
   * - ``dynamic_selection``
     - B
     - Sim
     - Não
     - Histórica de um passo, multipasso ou ``in_sample``
   * - ``ensemble`` / ``residual_composite``
     - A/B, conforme os componentes
     - Sim
     - Não
     - Dos componentes; a correção composta também declara sua fonte

``in_sample`` exige valores ajustados da base e é experimental; não equivale a
resíduos fora da amostra. Corretores sequenciais têm restrições adicionais descritas
em :doc:`models`. Para covariáveis, ``past`` e ``future`` seguem :doc:`exogenous`;
para a origem e a cauda dos resíduos, veja :doc:`temporal_validation`.

Correção aditiva
----------------

O modelo-base ``b`` é ajustado; os resíduos ``e = y - b`` são gerados dentro do treino
pela fonte configurada; o corretor aprende ``e[t]`` a partir das ``w`` últimas entradas.
Na variante A (multipasso), a janela do corretor é alimentada com os próprios resíduos
**previstos** após a origem — nunca com resíduos observados no futuro.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", window=7, alpha=1.0,
                     residual_source="historical_oof_1step")

Vários estágios
---------------

O estágio *k* é um híbrido residual cuja base é o estágio *k−1*; o alvo do estágio *k*
é o erro do modelo inteiro anterior, gerado dentro do treino. Até 3 estágios.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", extra_stages=["linear"])

Por padrão os estágios extras repetem janela, alfa e fonte de resíduo do primeiro.
``stage_params`` muda isso por estágio; na busca,
``AutoHybridExperiment(stage_params="per_stage")`` também varia a janela e o alfa do
estágio extra no refinamento.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", extra_stages=["linear"],
                     stage_params=[{"window_size": 28, "alpha": 0.5}])

Decomposição
------------

``y = s + v``. A base prevê a parte suave ``s`` e o corretor, a volátil ``v``.

``ma``
   média móvel **causal** (``s[t]`` usa ``y`` até ``t``), com janela escolhida pela
   curtose da parte volátil mais próxima de 3, calculada só no treino. Recalculada
   causalmente em qualquer contexto: vale nas variantes A e B.
``stl``
   STL robusta ajustada só no treino; só na variante A.

.. code-block:: python

   exp.create_decomposition("linear", "mlp", method="ma")       # janela pela curtose
   exp.create_decomposition("linear", "mlp", method="ma", ma_window=14)
   exp.create_decomposition("linear", "mlp", method="stl")

Combinação fixa
---------------

Bases combinadas com pesos fixados no ajuste: ``equal`` ou ``inverse_mse`` (inverso do
erro de um passo fora da amostra, medido no próprio treino).

.. code-block:: python

   exp.create_combination(["arima", "knn"], weights="inverse_mse")

Combinação de corretores: vários corretores sobre o mesmo resíduo,
``ŷ = b + α·Σ wⱼ r̂ⱼ``. Com ``inverse_mse``, os pesos vêm do erro de cada corretor nas
últimas linhas do seu próprio treino, ajustado nas anteriores.

.. code-block:: python

   exp.create_hybrid("arima", "mlp", combine_correctors=["knn", "linear"],
                     combination_weights="inverse_mse")

Seleção dinâmica (só variante B)
--------------------------------

Um grupo de corretores (mais a opção de **não corrigir**). A cada passo, os resíduos
logo antes da origem são comparados com uma biblioteca de situações passadas (o DSEL,
formado por erros de um passo **fora da amostra** numa cauda do treino, nunca na janela
que pontua) e os ``k`` vizinhos mais parecidos decidem:

``dref``
   usa o corretor de menor erro nesses vizinhos — ou nenhum.
``local``
   ajusta uma Kernel Ridge pequena nos vizinhos, de (previsão da base, correção) para o
   valor observado, só para aquele passo.

Na busca, a grade é a do legado (Silva et al., 2020): ``k ∈ {10, 5, 20}``,
``lag ∈ {7, 14}`` e, no ``local``, ``local_alpha ∈ {1, 0.1}`` (regularização da Kernel Ridge, não a escala
:math:`\alpha` da correção: a seleção dinâmica soma a correção escolhida sem escala); os valores padrão vêm primeiro.

Sem observação entre os passos não há o que selecionar: na variante A a estratégia é
recusada.

.. code-block:: python

   exp = AutoHybridExperiment(fh=7, variant="B").fit(y)
   result = exp.compare_models(include=("standalone", "residual", "dynamic"))

Na busca
--------

.. code-block:: python

   result = exp.compare_models(
       include=("standalone", "residual", "multistage", "decomposition", "combination")
   )

``include`` aceita ``"standalone"`` (obrigatório), ``"residual"`` (com ele, o padrão),
``"multistage"``, ``"decomposition"``, ``"combination"``, ``"ensemble"``
(:doc:`ensembles`) e ``"dynamic"`` (só na variante B). ``"multistage"`` e ``"dynamic"``
partem das estruturas residuais e exigem ``"residual"``.

As etapas da busca (S0–S4), o orçamento, o prazo de relógio e o ledger estão em
:doc:`search_space`.

.. seealso::

   Tutoriais: :doc:`../tutorials/notebooks/02_hybrid_selection`, :doc:`../tutorials/notebooks/08_advanced_families_and_tuning`, :doc:`../tutorials/notebooks/23_zhang_series`.
