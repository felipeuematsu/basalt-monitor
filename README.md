# basalt-monitor

Monitor de recursos de terminal para servidores [Basalt](https://github.com/jesdga95/basalt)
(engine de inferência local compatível com OpenAI/Anthropic, para GPUs NVIDIA Blackwell).
Arquivo único, só a biblioteca padrão do Python 3.8+, zero dependências.

No estilo do monitor do Strata para stacks de LLM locais, mas falando o formato do Basalt:
lê `GET /metrics` (JSON ou Prometheus) e o stream ao vivo `GET /api/state/stream` (SSE,
a mesma fonte do dashboard web), com fallback automático para polling quando o stream
não existe.

## O que mostra

Layout do monitor do Strata (cabeçalho + linha "Model state" + grade de tiles
2×4 + barras e tabela embaixo) sobre todos os dados funcionais do Basalt —
sem abas nem teclas falsas: tudo que existe de verdade em `/metrics` e no
stream de estado:

- **Cabeçalho**: `BASALT / MONITOR`, URL, modelo + contexto, estado com o texto
  da fase (● Generating a reply · 38%, ● Waiting for a request) e chip de
  conexão (● live / ○ poll / × offline) com relógio ou `STALE` quando o dado
  envelhece
- **Faixa de sinal**: campos fixos — tok/s, fila, GPU mais quente, slots, VRAM,
  lifetime — com tendência ▲/▼ sobre a janela de 60s do servidor; terminal
  estreito corta campos do fim da lista de prioridade (a ordem nunca embaralha)
- **Model state**: os cinco estados com o atual em destaque, os números do
  progresso (`282 / 1,024 tokens · 28%`) e a barra de progresso
- **Tiles** (Speed, GPU load, VRAM, GPU temp / Power, PCIe, CPU, Disk read):
  valor grande + nota + sparkline de 60s; com 2+ placas, a agregação do strata
  (carga da placa mais ocupada, VRAM/potência somadas, temp da mais quente,
  link mais lento) + faixa **Cards** por placa
- **TASKS**: slots do engine rodando em paralelo (decoding / prefill / idle /
  preempted), com tok/s individual por slot, sparkline, agente (api·model),
  progresso e fila; o excedente vira "+N more", então o conjunto de painéis não
  pisca conforme a carga muda
- **RESOURCES · LOCATION**: onde cada recurso vive: **VRAM** por placa (bus
  PCI, split experts / kv / other, slots de experts em cache), **RAM**
  (experts, page cache, other) e **SSD** (conversas estacionadas com bytes e
  evictions, spill de experts, leitura/escrita — o Basalt não amostra escrita:
  mostra "—")
- **BATCHING / PARALLEL**: slots ocupados, fases, experts, espera mais antiga
- **SESSION / ENGINE · MODELS**: totais de vida (Done, cache-hit, recordes,
  médias), fatos do engine (versão, cuda, CPU, clocks) e modelos do router com
  status/contexto — ENGINE e MODELS são um painel fundido e o título se adapta
  (sem modelos no router, o painel é só "ENGINE")
- **Embaixo**: as barras do strata (Context fill, Experts in VRAM, System RAM +
  o **Experts in RAM** próprio do Basalt) ao lado da tabela **Recent requests**
  — TIME STATUS PROMPT REUSED OUTPUT TOK/S DURATION, números alinhados à
  direita; quando todos os pedidos compartilham o mesmo path, ele aparece uma
  vez no título da tabela (id e slot vivem em TASKS e no `--json`)
- **Cor com uma só linguagem**: acima de 85% fica vermelho, 70-85% amarelo,
  valores quietos recuam (dim); `idle` do servidor é descanso, nunca "verde
  ativo"; pedidos `done` recuam e `error` grita. As faixas de temperatura
  (≥80/>90 °C) são intencionalmente diferentes das de carga (≥70/>85%):
  escalas físicas diferentes, mesma linguagem. Setas de tendência têm
  polaridade por campo: tok/s subindo = verde; carga subindo = amarelo
  (aproxima do vermelho), caindo = recua

## Uso

```bash
python3 basalt_monitor.py http://127.0.0.1:8080          # watch ao vivo (SSE)
python3 basalt_monitor.py http://127.0.0.1:8080 --once   # snapshot único
```

Servidor com API key responde 401 sem autenticação: passe `--api-key` ou defina
`BASALT_API_KEY` no ambiente.

## Opções

| Flag | Efeito |
| --- | --- |
| `URL` (posicional) ou `--url` | endereço do servidor (padrão `http://127.0.0.1:8080`, env `BASEALT_URL`) |
| `--api-key CHAVE` | chave do servidor (env `BASEALT_API_KEY`) |
| `--once` | snapshot único e sai (prefere um frame do stream de estado) |
| `--json` | snapshot parseado em JSON (implica `--once`) |
| `--no-stream` | força polling de `/metrics` em vez do stream SSE |
| `--model NOME` | fixa o serviço de um modelo (`?model=NOME`); usa polling |
| `--prometheus` | lê o formato Prometheus (`basalt_*`) em vez de JSON |
| `--interval N` | segundos de refresh no watch (padrão 1.0) |
| `--width N` | largura de renderização (padrão: terminal, máx. 160; ≥112 usa duas colunas) |
| `--no-color` / `--color` | desliga / força cores ANSI |
| `--ascii` | glifos e bordas ASCII (console legado que não mostra Unicode) |
| `--timeout N` | timeout HTTP em segundos (padrão 5) |

## Testes

```bash
python3 run_tests.py    # 169 testes contra mock_basalt.py, sem servidor real
python3 mock_basalt.py  # servidor fake para teste manual: SSE, 4 slots paralelos, fila
```

## Uso no servidor

```bash
git clone https://github.com/felipeuematsu/basalt-monitor.git
cd basalt-monitor
python3 basalt_monitor.py http://127.0.0.1:8080 --once
```

Memória limitada de propósito: só o último frame fica em memória, o histórico de tok/s
por slot vem do próprio servidor (60 amostras) e o redesenho é limitado a ~4 fps.
