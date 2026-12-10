# basalt-monitor

Monitor de recursos de terminal para servidores [Basalt](https://github.com/jesdga95/basalt)
(engine de inferência local compatível com OpenAI/Anthropic, para GPUs NVIDIA Blackwell).
Arquivo único, só a biblioteca padrão do Python 3.8+, zero dependências.

No estilo do monitor do Strata para stacks de LLM locais, mas falando o formato do Basalt:
lê `GET /metrics` (JSON ou Prometheus) e o stream ao vivo `GET /api/state/stream` (SSE,
a mesma fonte do dashboard web), com fallback automático para polling quando o stream
não existe.

## O que mostra

- **TASKS**: slots do engine rodando em paralelo (decoding / prefill / idle / preempted),
  com tok/s por slot, progresso de prefill, contexto, fila de espera, models, swap e réplicas
- **THROUGHPUT**: decode/prefill com histórico de 60s
- **GPU**: por placa, VRAM (incl. split de experts/KV), util, temperatura, potência,
  clocks, PCIe, expert slots
- **MEMORY/CPU**, **SERVING**, **ENGINE** e **RECENT REQUESTS**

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
| `--width N` | largura de renderização (padrão: terminal, máx. 100) |
| `--no-color` / `--color` | desliga / força cores ANSI |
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
