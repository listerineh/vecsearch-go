package hnsw

import (
	"sync"
	"testing"

	"github.com/listerineh/vecsearch-go/internal/dataset"
	"github.com/listerineh/vecsearch-go/internal/flat"
	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

const k = 10

func fixture(t testing.TB) (*vec.Matrix, *vec.Matrix, [][]topk.Result) {
	t.Helper()
	data, queries := dataset.Split(4000, 200, 32, 40, 0.75, 7)
	return data, queries, flat.BatchSearch(data, queries, k, 0)
}

func searchAll(ix interface {
	Search([]float32, int, int) []topk.Result
}, qs *vec.Matrix, ef int) [][]topk.Result {
	out := make([][]topk.Result, qs.Len())
	for i := range out {
		out[i] = ix.Search(qs.Row(i), k, ef)
	}
	return out
}

func checkGraph(t *testing.T, ix *Index) {
	t.Helper()
	for id, layers := range ix.links {
		for l, lst := range layers {
			if len(lst) > ix.maxLinks(l) {
				t.Fatalf("node %d layer %d: %d links > %d", id, l, len(lst), ix.maxLinks(l))
			}
			seen := map[uint32]bool{}
			for _, n := range lst {
				if n == uint32(id) {
					t.Fatalf("node %d links to itself on layer %d", id, l)
				}
				if seen[n] {
					t.Fatalf("node %d has duplicate link %d on layer %d", id, n, l)
				}
				if int(ix.levels[n]) < l {
					t.Fatalf("node %d links on layer %d to node %d whose top layer is %d", id, l, n, ix.levels[n])
				}
				seen[n] = true
			}
		}
	}
	if ix.Inserted() != ix.Len() {
		t.Fatalf("inserted %d of %d", ix.Inserted(), ix.Len())
	}
}

func TestRecallSerialAndParallelBuild(t *testing.T) {
	data, queries, truth := fixture(t)
	for _, workers := range []int{1, 8} {
		ix, err := Build(data, DefaultConfig(), workers)
		if err != nil {
			t.Fatal(err)
		}
		checkGraph(t, ix)
		r := dataset.Recall(searchAll(ix, queries, 64), truth, k)
		t.Logf("workers=%d recall@10(ef=64)=%.4f stats=%+v", workers, r, ix.Stats())
		if r < 0.95 {
			t.Errorf("workers=%d: recall %.4f < 0.95", workers, r)
		}
	}
}

func TestRecallGrowsWithEf(t *testing.T) {
	data, queries, truth := fixture(t)
	ix, _ := Build(data, Config{M: 8, EfConstruction: 64, Seed: 1}, 4)
	low := dataset.Recall(searchAll(ix, queries, 10), truth, k)
	high := dataset.Recall(searchAll(ix, queries, 200), truth, k)
	if high < low || high < 0.97 {
		t.Fatalf("recall ef=10 %.4f, ef=200 %.4f", low, high)
	}
}

func TestSerialBuildIsDeterministic(t *testing.T) {
	data := dataset.Clustered(1500, 16, 10, 0.3, 3)
	a, _ := Build(data, DefaultConfig(), 1)
	b, _ := Build(data, DefaultConfig(), 1)
	for id := range a.links {
		for l := range a.links[id] {
			x, y := a.links[id][l], b.links[id][l]
			if len(x) != len(y) {
				t.Fatalf("node %d layer %d differs", id, l)
			}
			for i := range x {
				if x[i] != y[i] {
					t.Fatalf("node %d layer %d differs", id, l)
				}
			}
		}
	}
}

// Inserts and searches running at the same time must be race-free (run with
// -race) and searches must only ever return inserted, valid ids.
func TestConcurrentInsertAndSearch(t *testing.T) {
	data, queries, _ := fixture(t)
	ix, err := New(data, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	n := data.Len()
	var wg sync.WaitGroup
	for w := range 4 {
		wg.Go(func() {
			for i := w; i < n; i += 4 {
				ix.Insert(uint32(i))
			}
		})
	}
	stop := make(chan struct{})
	var readers sync.WaitGroup
	for r := range 4 {
		readers.Go(func() {
			for i := r; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				for _, res := range ix.Search(queries.Row(i%queries.Len()), k, 32) {
					if int(res.ID) >= n {
						t.Errorf("id %d out of range", res.ID)
						return
					}
				}
			}
		})
	}
	wg.Wait()
	close(stop)
	readers.Wait()
	ix.Freeze()
	checkGraph(t, ix)
}

func TestFrozenIndexRejectsInsert(t *testing.T) {
	ix, _ := Build(dataset.Clustered(10, 4, 2, 0.1, 1), DefaultConfig(), 2)
	defer func() {
		if recover() == nil {
			t.Fatal("Insert on frozen index did not panic")
		}
	}()
	ix.Insert(3)
}

func TestEdgeCases(t *testing.T) {
	if _, err := New(vec.NewMatrix(1, 4), Config{M: 0, EfConstruction: 10}); err == nil {
		t.Fatal("M=0 accepted")
	}
	empty, _ := Build(vec.NewMatrix(0, 4), DefaultConfig(), 4)
	if got := empty.Search(make([]float32, 4), k, 10); got != nil {
		t.Fatalf("empty index returned %v", got)
	}
	one := dataset.Clustered(1, 4, 1, 0.1, 1)
	ix, _ := Build(one, DefaultConfig(), 4)
	if got := ix.Search(one.Row(0), k, 10); len(got) != 1 || got[0].ID != 0 {
		t.Fatalf("single row: %v", got)
	}
	small := dataset.Clustered(5, 4, 1, 0.5, 1)
	ix, _ = Build(small, DefaultConfig(), 4)
	if got := ix.Search(small.Row(2), 50, 10); len(got) != 5 {
		t.Fatalf("k > n returned %d results", len(got))
	}
	if got := ix.Search(small.Row(2), 0, 10); got != nil {
		t.Fatalf("k=0 returned %v", got)
	}
}

func TestShardedMatchesRecall(t *testing.T) {
	data, queries, truth := fixture(t)
	s, err := BuildSharded(data, DefaultConfig(), 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if s.Shards() != 4 {
		t.Fatalf("shards %d", s.Shards())
	}
	r := dataset.Recall(searchAll(s, queries, 64), truth, k)
	if r < 0.95 {
		t.Fatalf("sharded recall %.4f", r)
	}
}

func BenchmarkSearchParallel(b *testing.B) {
	data, queries, _ := fixture(b)
	ix, _ := Build(data, DefaultConfig(), 0)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			ix.Search(queries.Row(i%queries.Len()), k, 64)
			i++
		}
	})
}
