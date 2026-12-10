# basalt-monitor

Monitor de recursos de terminal para servidores [Basalt](https://github.com/jesdga95/basalt)
(engine de inferência local compatível com OpenAI/Anthropic, para GPUs NVIDIA Blackwell).
Arquivo único, só a biblioteca padrão do Python 3.8+, zero dependências.

No estilo do monitor do Strata para stacks de LLM locais, mas falando o formato do Basalt:
lê `GET /metrics` (JSON ou Prometheus) e o stream ao vivo `GET /api/state/stream` (SSE,
a mesma fonte do dashboard web), com fallback automático para polling quando o stream
não existe.

## O que mostra

Template de painéis com borda, no estilo do strata monitor (colunas SERVING / PERFORMANCE /
BATCHING à esquerda, HARDWARE / RESOURCES / TASKS à direita, tabela RECENT REQUESTS em largura total):

- **TASKS**: slots do engine rodando em paralelo (decoding / prefill / idle / preempted),
  com tok/s individual por slot, sparkline de 60s, agente (api·model), progresso e fila.
  O quadro tem altura limitada pelo tamanho do terminal; o excedente vira "+N more", então
  o conjunto de painéis não pisca conforme a carga muda
- **PERFORMANCE**: velocidade total (tok/s), prefill, tendência com histórico de 60s e recordes
- **SERVING**: modelo, estado, fila, **contexto preenchido** (meter) e fase
- **HARDWARE**: por placa, **load %**, **temp**, potência, **VRAM usada/total (GiB)** com
  meter; **RAM do sistema**; **CPU % + cores + threads**; **disco leitura/escrita MB/s**
  (o Basalt não amostra escrita: mostra "—")
- **RESOURCES · LOCATION**: onde cada recurso vive: **VRAM** por placa (bus PCI, split
  experts / kv / other, slots de experts em cache), **RAM** (experts, page cache, other) e
  **SSD** (conversas estacionadas com bytes e evictions, spill de experts, leitura/escrita)
- **BATCHING / PARALLEL**: slots ocupados, fases, experts, espera mais antiga
- **SESSION / ENGINE / MODELS**: totais de vida, médias de latência, fatos do engine
  (commit, quant, kv) e modelos do router com status/contexto. Com terminal alto, o espaço
  sobra preenchido: médias, fatos e mais slots ociosos entram no quadro (sem estourar a altura)
- **RECENT REQUESTS**: id, estado, slot, prompt, saída, tok/s, duração e path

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
python3 run_tests.py    # 68 testes contra mock_basalt.py, sem servidor real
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
