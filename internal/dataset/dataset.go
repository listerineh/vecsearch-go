// Package dataset generates synthetic vectors and computes recall.
package dataset

import (
	"math"
	"math/rand/v2"

	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

// Clustered draws n unit vectors around `clusters` random unit centres,
// adds Gaussian noise whose expected L2 norm is `spread` (so the shape does
// not change with dim), then normalises them. With spread 0.75 a point's
// cosine to its centre is about 0.8. Real embeddings
// are clustered by topic, which uniform random vectors are not; uniform data
// makes every ANN index look worse than it is on text.
func Clustered(n, dim, clusters int, spread float64, seed uint64) *vec.Matrix {
	rng := rand.New(rand.NewPCG(seed, 42))
	centres := vec.NewMatrix(clusters, dim)
	for i := range centres.Data {
		centres.Data[i] = float32(rng.NormFloat64())
	}
	for i := range clusters {
		vec.Normalize(centres.Row(i))
	}
	sigma := spread / math.Sqrt(float64(dim))
	m := vec.NewMatrix(n, dim)
	for i := range n {
		c := centres.Row(rng.IntN(clusters))
		row := m.Row(i)
		for j := range row {
			row[j] = c[j] + float32(rng.NormFloat64()*sigma)
		}
		vec.Normalize(row)
	}
	return m
}

// Split draws n+nq points from one Clustered distribution and returns the
// first n as the corpus and the rest as queries: queries share the corpus's
// centres but are not copies of indexed rows.
func Split(n, nq, dim, clusters int, spread float64, seed uint64) (data, queries *vec.Matrix) {
	all := Clustered(n+nq, dim, clusters, spread, seed)
	return all.Slice(0, n), all.Slice(n, n+nq)
}

// Recall is the mean fraction of the true top-k ids found in got, over all
// queries. Both lists hold one result slice per query.
func Recall(got, truth [][]topk.Result, k int) float64 {
	if len(truth) == 0 {
		return 0
	}
	var sum float64
	for i := range truth {
		want := truth[i]
		if len(want) > k {
			want = want[:k]
		}
		set := make(map[uint32]struct{}, len(want))
		for _, r := range want {
			set[r.ID] = struct{}{}
		}
		hit := 0
		for j, r := range got[i] {
			if j >= k {
				break
			}
			if _, ok := set[r.ID]; ok {
				hit++
			}
		}
		if len(want) > 0 {
			sum += float64(hit) / float64(len(want))
		}
	}
	return sum / float64(len(truth))
}
