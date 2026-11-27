# vecsearch-go

[English](#english) · [Español](#español)

## English

An HNSW vector index in pure Go, built and searched on every core. Nothing outside the standard library is used.

On 100,000 vectors of 384 dimensions it answers 21,188 queries per second on 12 goroutines at recall@10 0.998: 41× the throughput of an exact scan. Building the graph on 12 workers took 13.2 s against 61.6 s on one. On real embeddings (BEIR SciFact, 5,183 abstracts, bge-small) the parallel build takes 0.11 s instead of 1.09 s with recall@10 0.986. Every number, its command and the machine load during the run are in [`docs/verified-facts.md`](docs/verified-facts.md).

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
- **Parallelism between queries, not inside one.** Splitting an exact scan over 8 goroutines cut its latency 4.3×. Splitting HNSW into 8 graphs made a query 1.5–2.1× slower and lowered recall, because each shard repeats the beam search. The benchmark keeps both paths so the result can be checked.
- **Pure Go, float32, no SIMD or quantisation.** This keeps the code readable and portable. The dot product is unrolled by eight with independent accumulators. Quantising to int8 would cut memory traffic 4×, and it is the next thing to measure.
- **Clustered synthetic data, not uniform.** Uniform random 384-dim vectors are close to equidistant, which makes every ANN index look broken. The generator scales noise by 1/√dim so its shape does not depend on the dimension.

### Limits

- The machine was busy during the published run (load average up to 19 on 12 CPUs). The scaling past 4 workers is a lower bound until an idle run replaces it.
- No deletes, no persistence: the index is rebuilt at start-up.
- Not compared with pgvector. rag-evals' 6 ms p50 includes embedding the query and a database round trip.

### License

MIT.

---

## Español

Un índice vectorial HNSW en Go puro, que se construye y se consulta usando todos los núcleos. Solo depende de la biblioteca estándar.

Sobre 100.000 vectores de 384 dimensiones responde 21.188 consultas por segundo con 12 goroutines y recall@10 de 0,998, 41 veces más que el escaneo exacto. Construir el grafo con 12 workers tomó 13,2 s, contra 61,6 s con uno. Con embeddings reales (BEIR SciFact, 5.183 abstracts, bge-small) la construcción paralela tarda 0,11 s en vez de 1,09 s, con recall@10 de 0,986. Todas las cifras, su comando y la carga de la máquina durante la corrida están en [`docs/verified-facts.md`](docs/verified-facts.md).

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
- **Paralelismo entre consultas, no dentro de una.** Partir el escaneo exacto en 8 goroutines bajó su latencia 4,3 veces. Partir HNSW en 8 grafos hizo cada consulta 1,5 a 2,1 veces más lenta y bajó el recall.
- **Go puro, float32, sin SIMD ni cuantización**, por legibilidad. Cuantizar a int8 es lo siguiente que conviene medir.
- **Datos sintéticos en clusters, no uniformes.** Los vectores uniformes en 384 dimensiones son casi equidistantes y hacen que cualquier índice ANN parezca roto.

### Límites

- La máquina estaba ocupada durante la corrida publicada (carga de hasta 19 en 12 CPUs). El escalado por encima de 4 workers es una cota inferior hasta repetirlo con la máquina libre.
- No hay borrado ni persistencia.
- Sin comparación directa con pgvector: los 6 ms de rag-evals incluyen generar el embedding y el viaje a la base de datos.

### Licencia

MIT.
