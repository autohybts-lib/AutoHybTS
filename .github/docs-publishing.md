# Publicação da documentação

Após um push na main, a CI compila os dois idiomas com Sphinx. Se as duas
compilações passarem, o job publish-docs acompanha o Read the Docs. Para repetir
só a publicação, use Actions → Publish documentation → Run workflow na main.
PRs e tags não acionam essa publicação. O envio ao PyPI é independente.

| Idioma | Projeto no Read the Docs | Arquivo de configuração | Secret do GitHub |
| --- | --- | --- | --- |
| Português | autohybts | documentation/.readthedocs.yaml | RTD_PT_HOOK |
| Inglês | autohybts-english | .readthedocs.yaml | RTD_EN_HOOK |

Configure main como branch padrão e mantenha latest ativa nos dois projetos.
Em Settings → Integrations, confira se o evento de push chegou e qual resposta
o servidor devolveu. Se a integração nativa já iniciou o build, a CI aguarda
o resultado. Se o commit já foi publicado, não pede outro build.

## Disparo alternativo pela CI

1. Em cada projeto do Read the Docs, abra Settings → Integrations e crie
   ou reutilize uma integração Generic API. Copie o número no fim do endereço
   da integração e o token específico dessa integração.
2. Em GitHub → Settings → Secrets and variables → Actions, crie o secret
   indicado na tabela. O valor é o número seguido de dois-pontos e do token
   da mesma integração, no formato ID:TOKEN. Não use um token pessoal.
3. Execute o workflow manualmente na main. Confira nos logs o commit e a
   versão em cada idioma. O workflow faz uma única solicitação por idioma
   se a integração nativa não estiver construindo o commit esperado.

Sem o secret, o job aguarda o build nativo por até 20 minutos, inclusive
quando uma execução é cancelada e outra começa em seguida. Se o commit
continuar ausente, o job indica qual secret configurar. Se o build falhar, confira o log no projeto correspondente.
O job só confirma o resultado após verificar o commit do build de latest e a
versão exibida no título da página pública. Se a main avançar, use a execução
mais recente. O teste de publicação não depende da versão estável do PyPI.

[Integração Generic API](https://docs.readthedocs.com/platform/stable/guides/setup/git-repo-manual.html)
