// Package flat is exact nearest-neighbour search: score every row. It is the
// ground truth for recall and the baseline HNSW has to beat.
package flat

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

// Search scans every row of m on the calling goroutine.
func Search(m *vec.Matrix, q []float32, k int) []topk.Result {
	return scan(m, q, k, 0)
}

func scan(m *vec.Matrix, q []float32, k int, offset uint32) []topk.Result {
	h := topk.New(k)
	n := m.Len()
	for i := 0; i < n; i++ {
		s := vec.Dot(q, m.Row(i))
		if !h.Full() || s > h.Worst() {
			h.Push(offset+uint32(i), s)
		}
	}
	return h.Sorted()
}

// SearchParallel splits the rows into shards, scans each on its own
// goroutine and merges the partial top-k lists. This lowers the latency of
// one query; it does not raise throughput when many queries are in flight.
func SearchParallel(m *vec.Matrix, q []float32, k, shards int) []topk.Result {
	n := m.Len()
	if shards <= 1 || n < 2*shards {
		return Search(m, q, k)
	}
	parts := make([][]topk.Result, shards)
	var wg sync.WaitGroup
	for s := range shards {
		from, to := s*n/shards, (s+1)*n/shards
		wg.Go(func() {
			parts[s] = scan(m.Slice(from, to), q, k, uint32(from))
		})
	}
	wg.Wait()
	return topk.Merge(k, parts...)
}

// BatchSearch answers every row of queries using a fixed pool of workers
// that pull the next query index from an atomic counter.
func BatchSearch(m, queries *vec.Matrix, k, workers int) [][]topk.Result {
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	out := make([][]topk.Result, queries.Len())
	var next atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(out) {
					return
				}
				out[i] = Search(m, queries.Row(i), k)
			}
		})
	}
	wg.Wait()
	return out
}
