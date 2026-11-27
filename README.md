# vecsearch-go

[English](#english) · [Español](#español)

## English

An HNSW vector index in pure Go, built and searched on every core. Nothing outside the standard library is used.

On real embeddings (BEIR SciFact, 5,183 abstracts, bge-small, 384 dims) it serves 118,993 queries per second on 12 goroutines at recall@10 0.985, 8.75× one goroutine, because searches on a built index take no locks. On 8 workers the graph builds in 0.11 s instead of 0.79 s. On 100,000 synthetic vectors it is 41× the throughput of an exact scan at recall 0.998. Every number, its command and the machine load during the run are in [`docs/verified-facts.md`](docs/verified-facts.md).

### What is in it

- `internal/hnsw`: the graph (Malkov and Yashunin 2016), with the neighbour-selection heuristic.
  - Concurrent `Insert` with one mutex per node.
  - An `RWMutex` held exclusively only when the top layer grows.
  - A frozen, lock-free read path once `Build` returns.
  - Per-search scratch from a `sync.Pool`, and a visited set that is never cleared (generation stamps).
- `internal/flat`: exact search. It gives the ground truth and the baseline, and comes in single, sharded (one query over many goroutines) and batched (a worker pool over many queries) forms.
- `cmd/vecbench`: build time by worker count, recall vs `ef`, throughput by worker count, single-query latency with sharding. It writes Markdown and JSON, and takes `-cpuprofile` for `go tool pprof`.
- `cmd/vecserve`: `POST /search` and `GET /healthz`. A semaphore caps concurrent searches at GOMAXPROCS, and a request that is cancelled while waiting gets a 503. Timeouts and graceful shutdown are configured.

Concurrency design, and why the index freezes: [`docs/design.md`](docs/design.md).

### Run it

```bash
go test -race ./...
go run ./cmd/vecbench -synthetic 100000                     # synthetic clustered data
python scripts/export_scifact.py --scifact ../rag-evals/data/scifact --out data   # needs fastembed
go run ./cmd/vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs
go run ./cmd/vecserve -corpus data/corpus.fvecs -ids data/corpus.ids
```

The SciFact vectors come from the same corpus that [rag-evals](https://github.com/listerineh/rag-evals) searches with pgvector. They are not committed; the script regenerates them.

### Decisions

- **Freeze after build instead of locking every read.** Even a read lock writes to a shared cache line, and a built graph never changes. Inserting into a frozen index panics, so the lock-free path cannot meet a writer.
- **Parallelism between queries, not inside one.** Splitting an exact scan over 8 goroutines cut its latency 3.1×. Splitting HNSW into 8 graphs made a query 1.3–2.1× slower and lowered recall, because each shard repeats the beam search. The benchmark keeps both paths so the result can be checked.
- **Pure Go, float32, no SIMD or quantisation.** This keeps the code readable and portable. The dot product is unrolled by eight with independent accumulators. Quantising to int8 would cut memory traffic 4×, and it is the next thing to measure.
- **Clustered synthetic data, not uniform.** Uniform random 384-dim vectors are close to equidistant, which makes every ANN index look broken. The generator scales noise by 1/√dim so its shape does not depend on the dimension.

### Limits

- The 100k synthetic run was on a busy machine (load average up to 19 on 12 CPUs); its scaling past 4 workers is a lower bound. The SciFact numbers are from an idle run.
- No deletes, no persistence: the index is rebuilt at start-up.
- Not compared with pgvector. rag-evals' 6 ms p50 includes embedding the query and a database round trip.

### License

MIT.

---

## Español

Un índice vectorial HNSW en Go puro, que se construye y se consulta usando todos los núcleos. Solo depende de la biblioteca estándar.

Con embeddings reales (BEIR SciFact, 5.183 abstracts, bge-small, 384 dimensiones) responde 118.993 consultas por segundo con 12 goroutines y recall@10 de 0,985, 8,75 veces lo que logra una sola, porque las búsquedas sobre el índice ya construido no toman locks. Con 8 workers el grafo se construye en 0,11 s en vez de 0,79 s. Sobre 100.000 vectores sintéticos rinde 41 veces más que el escaneo exacto, con recall de 0,998. Todas las cifras, su comando y la carga de la máquina durante la corrida están en [`docs/verified-facts.md`](docs/verified-facts.md).

### Qué incluye

- `internal/hnsw`: el grafo, con la heurística de selección de vecinos.
  - Inserciones concurrentes con un mutex por nodo.
  - Un `RWMutex` que solo se toma en exclusiva cuando crece la capa superior.
  - Lectura sin locks una vez que termina `Build`.
  - Memoria de trabajo de cada búsqueda en un `sync.Pool`.
- `internal/flat`: búsqueda exacta, la verdad de referencia, en tres variantes:
  - Simple.
  - Particionada: una consulta repartida en varias goroutines.
  - Por lotes: un pool de workers sobre muchas consultas.
- `cmd/vecbench`: el benchmark completo, con salida en Markdown y JSON, y `-cpuprofile` para `pprof`.
- `cmd/vecserve`: API HTTP. Un semáforo limita las búsquedas simultáneas; incluye timeouts y apagado ordenado.

### Cómo correrlo

```bash
go test -race ./...
go run ./cmd/vecbench -synthetic 100000
go run ./cmd/vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs
```

### Decisiones

- **Congelar el índice tras construirlo, en vez de bloquear cada lectura.** Hasta un read lock escribe en una línea de caché compartida, y un grafo construido no cambia.
- **Paralelismo entre consultas, no dentro de una.** Partir el escaneo exacto en 8 goroutines bajó su latencia 3,1 veces. Partir HNSW en 8 grafos hizo cada consulta 1,3 a 2,1 veces más lenta y bajó el recall.
- **Go puro, float32, sin SIMD ni cuantización**, por legibilidad. Cuantizar a int8 es lo siguiente que conviene medir.
- **Datos sintéticos en clusters, no uniformes.** Los vectores uniformes en 384 dimensiones son casi equidistantes y hacen que cualquier índice ANN parezca roto.

### Límites

- La corrida sintética de 100k se hizo con la máquina ocupada (carga de hasta 19 en 12 CPUs); su escalado por encima de 4 workers es una cota inferior. Las cifras de SciFact son de una corrida con la máquina libre.
- No hay borrado ni persistencia.
- Sin comparación directa con pgvector: los 6 ms de rag-evals incluyen generar el embedding y el viaje a la base de datos.

### Licencia

MIT.
