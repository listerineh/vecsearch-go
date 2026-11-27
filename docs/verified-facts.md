# Verified facts

Only numbers that were measured, with the command and conditions. Anything not measured is listed as such.

## Machine and conditions

- Mac (darwin/arm64), 12 CPUs as reported by Go, Go 1.27.4, `GOMAXPROCS=12`.
- **SciFact: 2026-11-27 07:32 UTC, run by the user from their own terminal with the machine otherwise free** (load average not recorded).
- **Synthetic 100k: 2026-11-27 05:07 UTC, machine not idle.** Load average was 6.5 before the run and 19.0 after it (it includes the benchmark's own up to 12 threads, plus other work). Its rows with 8 and 12 workers are lower bounds. The SciFact rerun shows how much that load cost: at 12 workers throughput scaled 8.75× idle against 3.36× busy.
- Raw output: [`results/scifact.json`](../results/scifact.json) / [`.md`](../results/scifact.md), [`results/synthetic-100k.json`](../results/synthetic-100k.json) / [`.md`](../results/synthetic-100k.md).

## Datasets

- **SciFact**: 5,183 BEIR SciFact abstracts ("title text") and 1,109 claims as queries, embedded with `BAAI/bge-small-en-v1.5` (384 dims, unit length) by [`scripts/export_scifact.py`](../scripts/export_scifact.py). The embedding took 325.9 s for the corpus and 7.2 s for the queries on the same machine (fastembed, ONNX, CPU).
- **Synthetic 100k**: 100,000 unit vectors, 384 dims, 500 clusters, noise norm 0.75, plus 1,000 queries from the same clusters (`dataset.Split`, seed 1). It is synthetic: a stand-in for a larger corpus, not text embeddings.

Ground truth is exact top-10 by dot product (`flat.BatchSearch`). Recall@10 = share of the true top 10 returned. HNSW: M=16, efConstruction=200.

## SciFact (5,183 × 384)

`go run ./cmd/vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs -out results/scifact.json`

| build workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 0.787 | 1.00× | 0.9940 |
| 4 | 0.199 | 3.97× | 0.9927 |
| 8 | 0.106 | 7.43× | 0.9899 |
| 12 | 0.110 | 7.17× | 0.9849 |

| ef | recall@10 | QPS, 1 core |
|---|---|---|
| 16 | 0.9311 | 38,217 |
| 64 | 0.9849 | 13,623 |
| 256 | 0.9905 | 4,899 |

| search workers | HNSW QPS (ef=64) | speedup | exact QPS |
|---|---|---|---|
| 1 | 13,593 | 1.00× | 3,921 |
| 4 | 55,008 | 4.05× | 16,033 |
| 8 | 104,198 | 7.67× | 29,847 |
| 12 | 118,993 | 8.75× | 32,025 |

Single query, p50: exact 243 µs on one goroutine, 78 µs split over 8; HNSW 71 µs unsharded, 93 µs over 8 shards (recall 0.9861 → 0.9633).

An earlier run the same day on the busy machine (load ≈ 19) gave 47,467 QPS at 12 workers (3.36×); it is replaced by the table above.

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

1. **Lock-free reads scale.** With the machine free, SciFact search throughput grew 4.05× on 4 workers, 7.67× on 8 and 8.75× on 12 (13,593 → 118,993 QPS). The last four workers add little; the Go-reported 12 CPUs likely include efficiency cores, which this run cannot confirm.
2. **The parallel build keeps recall.** With 8 workers the SciFact build is 7.4× shorter (0.79 → 0.11 s) and recall@10 at ef=64 goes from 0.9940 to 0.9899; 12 workers are no faster and lose a little more (0.9849). At 100k, 12 workers cut the build 4.65× (busy machine) with recall 0.9992 → 0.9984.
3. **At 100k, HNSW is 28–41× faster than exact search** at recall 0.998 (busy-machine run). On SciFact it is only 3–4× faster, because 5,183 rows are cheap to scan.
4. **Sharding one query helps exact search and hurts HNSW.** Splitting the exact scan over 8 goroutines cut its p50 from 243 to 78 µs on SciFact. Splitting HNSW into 8 graphs made it slower (71 → 93 µs on SciFact, 326 → 695 µs at 100k) and lowered recall, because each shard runs the whole beam search again. To lower HNSW latency, add cores to throughput, not to one query.

## Correctness checks (not performance claims)

- `go test -race ./...` passes locally (Go 1.27.4, darwin/arm64), including concurrent `Insert` + `Search` on the same index and a parallel build that checks every adjacency list (no self links, no duplicates, degree ≤ limit, links only to nodes present on that layer).
- A one-worker build is deterministic for a seed (test compares every edge of two builds).
- 2026-11-27, GitHub Actions `ubuntu-latest`, commit `55488aa`: gofmt, `go vet`, `go test -race` (no skipped tests), govulncheck and the 50k synthetic benchmark smoke run passed.

## Not measured

- Idle-machine run of the synthetic set: `go run ./cmd/vecbench -synthetic 100000 -out results/synthetic-100k.json`.
- Comparison with pgvector. rag-evals reports a 6.0 ms p50 for its vector search, but that includes embedding the query and a Postgres round trip, so it is not comparable with the in-process numbers here.
- HTTP server (`vecserve`) latency under load.
