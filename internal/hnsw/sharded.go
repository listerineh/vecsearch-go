package hnsw

import (
	"sync"

	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

// Sharded splits the rows into independent graphs and searches them all in
// parallel for each query, merging the partial top-k lists. It trades total
// work (each shard is searched with the full ef) for lower latency of a
// single query when cores are idle.
type Sharded struct {
	shards  []*Index
	offsets []uint32
}

// BuildSharded builds n shards one after the other, each with all workers.
func BuildSharded(m *vec.Matrix, cfg Config, n, workers int) (*Sharded, error) {
	n = max(1, min(n, m.Len()))
	s := &Sharded{}
	rows := m.Len()
	for i := range n {
		from, to := i*rows/n, (i+1)*rows/n
		c := cfg
		c.Seed = cfg.Seed + uint64(i)
		ix, err := Build(m.Slice(from, to), c, workers)
		if err != nil {
			return nil, err
		}
		s.shards = append(s.shards, ix)
		s.offsets = append(s.offsets, uint32(from))
	}
	return s, nil
}

// Shards is the number of shards.
func (s *Sharded) Shards() int { return len(s.shards) }

// Search queries every shard on its own goroutine and merges the results.
func (s *Sharded) Search(q []float32, k, ef int) []topk.Result {
	if len(s.shards) == 1 {
		return s.shards[0].Search(q, k, ef)
	}
	parts := make([][]topk.Result, len(s.shards))
	var wg sync.WaitGroup
	for i, ix := range s.shards {
		wg.Go(func() {
			r := ix.Search(q, k, ef)
			for j := range r {
				r[j].ID += s.offsets[i]
			}
			parts[i] = r
		})
	}
	wg.Wait()
	return topk.Merge(k, parts...)
}
