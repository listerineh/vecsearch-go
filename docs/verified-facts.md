# Verified facts

Only numbers that were measured, with the command and conditions. Anything not measured is listed as such.

## Machine and conditions

- 2026-11-27, Mac (darwin/arm64), 12 CPUs as reported by Go, Go 1.27.4, `GOMAXPROCS=12`.
- **The machine was not idle.** Load average was 6.5 before the run and 19.0 after the 100k run (it includes the benchmark's own up to 12 threads, plus other work). Rows with 8 and 12 workers compete with that other load, so their speedups are lower bounds. A run on an idle machine is still pending (command below).
- Raw output: [`results/scifact.json`](../results/scifact.json) / [`.md`](../results/scifact.md), [`results/synthetic-100k.json`](../results/synthetic-100k.json) / [`.md`](../results/synthetic-100k.md).

## Datasets

- **SciFact**: 5,183 BEIR SciFact abstracts ("title text") and 1,109 claims as queries, embedded with `BAAI/bge-small-en-v1.5` (384 dims, unit length) by [`scripts/export_scifact.py`](../scripts/export_scifact.py). The embedding took 325.9 s for the corpus and 7.2 s for the queries on the same machine (fastembed, ONNX, CPU).
- **Synthetic 100k**: 100,000 unit vectors, 384 dims, 500 clusters, noise norm 0.75, plus 1,000 queries from the same clusters (`dataset.Split`, seed 1). It is synthetic: a stand-in for a larger corpus, not text embeddings.

Ground truth is exact top-10 by dot product (`flat.BatchSearch`). Recall@10 = share of the true top 10 returned. HNSW: M=16, efConstruction=200.

## SciFact (5,183 × 384)

`go run ./cmd/vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs -out results/scifact.json`

| build workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 1.094 | 1.00× | 0.9940 |
| 4 | 0.228 | 4.80× | 0.9927 |
| 12 | 0.111 | 9.87× | 0.9860 |

| ef | recall@10 | QPS, 1 core |
|---|---|---|
| 16 | 0.9318 | 38,264 |
| 64 | 0.9860 | 14,172 |
| 256 | 0.9916 | 5,072 |

| search workers | HNSW QPS (ef=64) | exact QPS |
|---|---|---|
| 1 | 14,106 | 3,792 |
| 4 | 34,975 | 8,599 |
| 12 | 47,467 | 11,871 |

Single query, p50: exact 490 µs on one goroutine, 114 µs split over 8; HNSW 109 µs unsharded, 163 µs over 8 shards.

## Synthetic (100,000 × 384)

`go run ./cmd/vecbench -synthetic 100000 -out results/synthetic-100k.json`

| build workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 61.55 | 1.00× | 0.9992 |
| 4 | 21.06 | 2.92× | 0.9993 |
| 12 | 13.25 | 4.65× | 0.9984 |

| search workers | HNSW QPS (ef=64) | exact QPS | HNSW ÷ exact |
|---|---|---|---|
| 1 | 5,385 | 193 | 28× |
| 4 | 14,183 | 452 | 31× |
| 12 | 21,188 | 517 | 41× |

Single query, p50: exact 5,553 µs on one goroutine, 2,667 µs over 8; HNSW 326 µs unsharded, 695 µs over 8 shards (recall 0.9986 → 0.9958).

## Findings

1. **The parallel build keeps recall.** With 12 workers recall@10 at ef=64 changed from 0.9940 to 0.9860 on SciFact and from 0.9992 to 0.9984 on 100k: a small loss, in exchange for a 9.9× and 4.65× shorter build.
2. **At 100k, HNSW is 28–41× faster than exact search** at recall 0.998. On SciFact it is only about 4× faster, because 5,183 rows are cheap to scan (exact takes 490 µs).
3. **Sharding one query helps exact search and hurts HNSW.** Splitting the exact scan over 8 goroutines cut its p50 from 490 to 114 µs on SciFact. Splitting HNSW into 8 graphs made it slower (109 → 163 µs on SciFact, 326 → 695 µs at 100k) and lowered recall, because each shard runs the whole beam search again. To lower HNSW latency, add cores to throughput, not to one query.
4. **Throughput did not reach linear scaling past 4 workers** (100k: 2.63× at 4, 3.93× at 12). On this run that cannot be told apart from the other load on the machine; the idle run below is needed before claiming a memory-bandwidth or core-type limit.

## Correctness checks (not performance claims)

- `go test -race ./...` passes locally (Go 1.27.4, darwin/arm64), including concurrent `Insert` + `Search` on the same index and a parallel build that checks every adjacency list (no self links, no duplicates, degree ≤ limit, links only to nodes present on that layer).
- A one-worker build is deterministic for a seed (test compares every edge of two builds).
- 2026-11-27, GitHub Actions `ubuntu-latest`, commit `55488aa`: gofmt, `go vet`, `go test -race` (no skipped tests), govulncheck and the 50k synthetic benchmark smoke run passed.

## Not measured

- Idle-machine run: `go run ./cmd/vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs -out results/scifact.json` and the same with `-synthetic 100000`, with nothing else running.
- Comparison with pgvector. rag-evals reports a 6.0 ms p50 for its vector search, but that includes embedding the query and a Postgres round trip, so it is not comparable with the in-process numbers here.
- HTTP server (`vecserve`) latency under load.
