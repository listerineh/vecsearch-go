
## data/corpus.fvecs

5183 rows, 1109 queries, dim 384, k=10, M=16, efConstruction=200. darwin/arm64, 12 CPUs, go1.27.4.

Graph: top layer 3, average layer-0 degree 18.3. Exact ground truth took 0.05s.

### Build

| workers | seconds | speedup | recall@10 (ef=64) |
|---|---|---|---|
| 1 | 0.787 | 1.00x | 0.9940 |
| 2 | 0.405 | 1.94x | 0.9930 |
| 4 | 0.199 | 3.97x | 0.9927 |
| 8 | 0.106 | 7.43x | 0.9899 |
| 12 | 0.110 | 7.17x | 0.9849 |

### Recall vs ef (one core)

| ef | recall@10 | QPS |
|---|---|---|
| 10 | 0.8852 | 51693 |
| 16 | 0.9311 | 38217 |
| 32 | 0.9705 | 23355 |
| 64 | 0.9849 | 13623 |
| 128 | 0.9896 | 8166 |
| 256 | 0.9905 | 4899 |

### Throughput (ef=64)

| workers | HNSW QPS | speedup | exact QPS | HNSW / exact |
|---|---|---|---|---|
| 1 | 13593 | 1.00x | 3921 | 3x |
| 2 | 28595 | 2.10x | 8083 | 4x |
| 4 | 55008 | 4.05x | 16033 | 3x |
| 8 | 104198 | 7.67x | 29847 | 3x |
| 12 | 118993 | 8.75x | 32025 | 4x |

### Single-query latency (sharded, ef=64)

| method | shards | p50 µs | p99 µs | recall@10 |
|---|---|---|---|---|
| exact | 1 | 243.0 | 308.7 | 1.0000 |
| exact | 2 | 136.3 | 202.4 | 1.0000 |
| exact | 4 | 90.1 | 292.9 | 1.0000 |
| exact | 8 | 77.8 | 105.8 | 1.0000 |
| hnsw | 1 | 71.3 | 103.1 | 0.9861 |
| hnsw | 2 | 82.8 | 134.4 | 0.9831 |
| hnsw | 4 | 82.2 | 116.2 | 0.9771 |
| hnsw | 8 | 92.8 | 134.5 | 0.9633 |

