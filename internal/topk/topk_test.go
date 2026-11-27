package topk

import (
	"math/rand/v2"
	"sort"
	"testing"
)

func TestHeapKeepsTopK(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, tc := range []struct{ n, k int }{{0, 5}, {3, 5}, {100, 1}, {1000, 10}, {50, 50}} {
		scores := make([]float32, tc.n)
		h := New(tc.k)
		for i := range scores {
			scores[i] = rng.Float32()
			h.Push(uint32(i), scores[i])
		}
		idx := make([]int, tc.n)
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
		got := h.Sorted()
		want := min(tc.k, tc.n)
		if len(got) != want {
			t.Fatalf("n=%d k=%d: len %d", tc.n, tc.k, len(got))
		}
		for i, r := range got {
			if r.ID != uint32(idx[i]) {
				t.Fatalf("n=%d k=%d pos %d: id %d want %d", tc.n, tc.k, i, r.ID, idx[i])
			}
		}
	}
}

func TestZeroK(t *testing.T) {
	h := New(0)
	h.Push(1, 1)
	if h.Len() != 0 {
		t.Fatal("k=0 kept a result")
	}
}

func TestMerge(t *testing.T) {
	a := []Result{{1, 0.9}, {2, 0.5}}
	b := []Result{{3, 0.8}, {4, 0.7}}
	got := Merge(3, a, b)
	if len(got) != 3 || got[0].ID != 1 || got[1].ID != 3 || got[2].ID != 4 {
		t.Fatalf("%v", got)
	}
}
