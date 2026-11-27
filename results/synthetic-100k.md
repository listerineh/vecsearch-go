
## synthetic clustered (500 clusters, noise norm 0.75)

100000 rows, 1000 queries, dim 384, k=10, M=16, efConstruction=200. darwin/arm64, 12 CPUs, go1.27.4.

Graph: top layer 4, average layer-0 degree 22.1. Exact ground truth took 0.64s.

### Build

| workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 61.554 | 1.00x | 0.9992 |
| 2 | 33.429 | 1.84x | 0.9992 |
| 4 | 21.062 | 2.92x | 0.9993 |
| 8 | 14.530 | 4.24x | 0.9988 |
| 12 | 13.248 | 4.65x | 0.9984 |

### Recall vs ef (one core)

| ef | recall@10 | QPS |
|---|---|---|
| 10 | 0.8425 | 13612 |
| 16 | 0.9294 | 9907 |
| 32 | 0.9878 | 8080 |
| 64 | 0.9984 | 5422 |
| 128 | 0.9988 | 3401 |
| 256 | 0.9990 | 1576 |

### Throughput (ef=64)

| workers | HNSW QPS | speedup | exact QPS | HNSW / exact |
|---|---|---|---|---|
| 1 | 5385 | 1.00x | 193 | 28x |
| 2 | 6949 | 1.29x | 215 | 32x |
| 4 | 14183 | 2.63x | 452 | 31x |
| 8 | 18571 | 3.45x | 504 | 37x |
| 12 | 21188 | 3.93x | 517 | 41x |

### Single-query latency (sharded, ef=64)

| method | shards | p50 µs | p99 µs | recall@10 |
|---|---|---|---|---|
| exact | 1 | 5553.0 | 8461.7 | 1.0000 |
| exact | 2 | 3991.8 | 4765.7 | 1.0000 |
| exact | 4 | 3223.3 | 8331.1 | 1.0000 |
| exact | 8 | 2667.2 | 4513.3 | 1.0000 |
| hnsw | 1 | 325.5 | 471.9 | 0.9986 |
| hnsw | 2 | 427.8 | 580.5 | 0.9985 |
| hnsw | 4 | 524.3 | 701.5 | 0.9980 |
| hnsw | 8 | 695.2 | 1091.0 | 0.9958 |

