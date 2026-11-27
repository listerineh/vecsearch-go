# Design notes

## Concurrency model

| Phase | Shared state | Synchronisation |
|---|---|---|
| Build, per insert | adjacency lists of the nodes it touches | one `sync.Mutex` per node; an insert holds at most one at a time, so there is no lock ordering to get wrong |
| Build, entry point | entry node and top layer | `sync.RWMutex`: read-locked to start an insert, write-locked only by an insert whose level is above the current top (O(log n) times per build) |
| Build, work split | next row to insert | `atomic.Int64` counter; workers pull rows, so a slow row does not leave a fixed partition idle |
| Search while building | adjacency lists | lists are copied under the node's mutex into per-search scratch |
| Search after `Build` | none | the index is frozen; reads take no lock. `sync.WaitGroup.Wait` in `Build` orders all writes before the `frozen` store, and every search loads `frozen` first |
| Per-search scratch | visited set, two heaps, neighbour buffer | `sync.Pool`, which keeps per-P caches, so goroutines do not share scratch |

The visited set is an array of generation stamps (`visited[id] == gen`), so a search never clears or allocates it.

## Why freeze after the build

Readers that take a mutex, even a read lock, write to the lock's cache line. With 12 goroutines searching, every hop on a shared node bounces that line between cores. A built index never changes, so the frozen path removes the locks entirely, and Go's memory model allows it because the `WaitGroup` and the atomic flag order the writes before the reads. Inserting into a frozen index panics, so the fast path cannot race with a write by accident.

## Two kinds of parallelism

- **Between queries** (`flat.BatchSearch`, the throughput table): each goroutine answers whole queries. Total work stays the same and throughput grows with cores until memory bandwidth or the core count runs out.
- **Within one query** (`flat.SearchParallel`, `hnsw.Sharded`): one query is split across goroutines. This lowers the latency of one query when cores are idle. For exact search the scan splits perfectly. For HNSW, every shard runs the full beam search with the same `ef`, so total work grows with the shard count, and the graph search already takes about 100 µs, so goroutine fan-out and the merge eat most of the gain (see the latency table in `verified-facts.md`).

## What is not here

- No SIMD intrinsics. The dot product is pure Go, unrolled by eight with independent accumulators.
- No quantisation (int8 or float16). Vectors are float32, 1.5 KB per 384-dim row.
- No deletes and no persistence: the index is rebuilt at start-up, which takes a fraction of a second for SciFact.
