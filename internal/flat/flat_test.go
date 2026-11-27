package flat

import (
	"testing"

	"github.com/listerineh/vecsearch-go/internal/dataset"
	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

func bruteForce(m *vec.Matrix, q []float32, k int) []topk.Result {
	all := make([]topk.Result, m.Len())
	for i := range all {
		all[i] = topk.Result{ID: uint32(i), Score: vec.Dot(q, m.Row(i))}
	}
	topk.SortResults(all)
	return all[:min(k, len(all))]
}

func equal(t *testing.T, got, want []topk.Result) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len %d want %d", len(got), len(want))
	}
	for i := range got {
		if got[i].ID != want[i].ID {
			t.Fatalf("pos %d: id %d want %d", i, got[i].ID, want[i].ID)
		}
	}
}

func TestSearchVariantsAgree(t *testing.T) {
	m, qs := dataset.Split(2000, 30, 24, 20, 0.75, 1)
	batch := BatchSearch(m, qs, 10, 4)
	for i := 0; i < qs.Len(); i++ {
		want := bruteForce(m, qs.Row(i), 10)
		equal(t, Search(m, qs.Row(i), 10), want)
		for _, shards := range []int{2, 3, 8} {
			equal(t, SearchParallel(m, qs.Row(i), 10, shards), want)
		}
		equal(t, batch[i], want)
	}
}

func TestSmallInputs(t *testing.T) {
	m := dataset.Clustered(3, 4, 1, 0.1, 1)
	if got := SearchParallel(m, m.Row(0), 10, 8); len(got) != 3 || got[0].ID != 0 {
		t.Fatalf("%v", got)
	}
	if got := Search(vec.NewMatrix(0, 4), make([]float32, 4), 5); len(got) != 0 {
		t.Fatalf("%v", got)
	}
}
