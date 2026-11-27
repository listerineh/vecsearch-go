
## data/corpus.fvecs

5183 rows, 1109 queries, dim 384, k=10, M=16, efConstruction=200. darwin/arm64, 12 CPUs, go1.27.4.

Graph: top layer 3, average layer-0 degree 18.2. Exact ground truth took 0.05s.

### Build

| workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 1.094 | 1.00x | 0.9940 |
| 2 | 0.431 | 2.54x | 0.9930 |
| 4 | 0.228 | 4.80x | 0.9927 |
| 8 | 0.118 | 9.29x | 0.9894 |
| 12 | 0.111 | 9.87x | 0.9860 |

### Recall vs ef (one core)

| ef | recall@10 | QPS |
|---|---|---|
| 10 | 0.8870 | 47303 |
| 16 | 0.9318 | 38264 |
| 32 | 0.9721 | 23643 |
| 64 | 0.9860 | 14172 |
| 128 | 0.9904 | 8369 |
| 256 | 0.9916 | 5072 |

### Throughput (ef=64)

| workers | HNSW QPS | speedup | exact QPS | HNSW / exact |
|---|---|---|---|---|
| 1 | 14106 | 1.00x | 3792 | 4x |
| 2 | 24731 | 1.75x | 6023 | 4x |
| 4 | 34975 | 2.48x | 8599 | 4x |
| 8 | 46027 | 3.26x | 11633 | 4x |
| 12 | 47467 | 3.36x | 11871 | 4x |

### Single-query latency (sharded, ef=64)

| method | shards | p50 µs | p99 µs | recall@10 |
|---|---|---|---|---|
| exact | 1 | 490.0 | 553.4 | 1.0000 |
| exact | 2 | 202.3 | 223.8 | 1.0000 |
| exact | 4 | 121.5 | 136.8 | 1.0000 |
| exact | 8 | 113.6 | 187.6 | 1.0000 |
| hnsw | 1 | 109.0 | 148.0 | 0.9893 |
| hnsw | 2 | 109.4 | 137.3 | 0.9830 |
| hnsw | 4 | 123.7 | 151.0 | 0.9768 |
| hnsw | 8 | 163.3 | 244.3 | 0.9700 |

