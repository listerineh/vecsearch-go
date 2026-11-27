package dataset

import (
	"math"
	"testing"

	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

func TestSplitIsUnitAndShared(t *testing.T) {
	data, qs := Split(300, 20, 64, 5, 0.75, 1)
	if data.Len() != 300 || qs.Len() != 20 || data.Dim != 64 {
		t.Fatalf("shapes %d %d %d", data.Len(), qs.Len(), data.Dim)
	}
	for i := 0; i < data.Len(); i++ {
		if n := vec.Dot(data.Row(i), data.Row(i)); math.Abs(float64(n)-1) > 1e-5 {
			t.Fatalf("row %d norm² %v", i, n)
		}
	}
	// Every query has a close corpus neighbour: they share centres.
	for i := 0; i < qs.Len(); i++ {
		best := float32(-1)
		for j := 0; j < data.Len(); j++ {
			best = max(best, vec.Dot(qs.Row(i), data.Row(j)))
		}
		if best < 0.4 {
			t.Fatalf("query %d best cosine %.2f", i, best)
		}
	}
}

func TestRecall(t *testing.T) {
	truth := [][]topk.Result{{{ID: 1}, {ID: 2}}, {{ID: 3}, {ID: 4}}}
	got := [][]topk.Result{{{ID: 2}, {ID: 9}}, {{ID: 3}, {ID: 4}}}
	if r := Recall(got, truth, 2); r != 0.75 {
		t.Fatalf("recall %v", r)
	}
	if Recall(nil, nil, 2) != 0 {
		t.Fatal("empty recall")
	}
}
