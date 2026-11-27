// Package hnsw is a Hierarchical Navigable Small World graph (Malkov and
// Yashunin, 2016) for maximum inner product search over unit vectors.
//
// Concurrency model:
//   - Insert may run on many goroutines at once. Each node's adjacency lists
//     are guarded by that node's own mutex, so two inserts only contend when
//     they touch the same node. The entry point is guarded by an RWMutex that
//     is held exclusively only by an insert that raises the top layer, which
//     happens about once every M inserts on the upper layers and rarely at the
//     top.
//   - Search may run concurrently with Insert; it then copies each adjacency
//     list under the node's mutex.
//   - After Build returns, the graph is frozen: searches read adjacency lists
//     and the entry point without any lock, so read throughput scales with
//     cores instead of contending on mutex cache lines.
package hnsw

import (
	"errors"
	"math"
	"math/rand/v2"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

const maxLevel = 16

// Config sets the graph shape.
type Config struct {
	// M is the number of links a node keeps on layers above 0; layer 0 keeps
	// up to 2*M, as in the paper.
	M int
	// EfConstruction is the candidate list size while inserting. Larger gives
	// a better graph and a slower build.
	EfConstruction int
	// Seed makes the layer assignment reproducible.
	Seed uint64
}

// DefaultConfig is M=16, efConstruction=200, the values most HNSW libraries
// ship with.
func DefaultConfig() Config { return Config{M: 16, EfConstruction: 200, Seed: 1} }

// ErrConfig is returned for a non-positive M or EfConstruction.
var ErrConfig = errors.New("hnsw: M and EfConstruction must be positive")

// Index is an HNSW graph over the rows of a matrix. The matrix is not
// copied and must not change while the index is used.
type Index struct {
	cfg    Config
	vecs   *vec.Matrix
	levels []uint8
	links  [][][]uint32 // links[node][layer]
	locks  []sync.Mutex

	epMu     sync.RWMutex
	entry    uint32
	top      int
	empty    bool
	inserted atomic.Int64
	frozen   atomic.Bool

	pool sync.Pool
}

// New prepares an index over vecs and draws each node's top layer from the
// seeded generator. No node is in the graph until it is inserted.
func New(vecs *vec.Matrix, cfg Config) (*Index, error) {
	if cfg.M <= 0 || cfg.EfConstruction <= 0 {
		return nil, ErrConfig
	}
	n := vecs.Len()
	ix := &Index{
		cfg:    cfg,
		vecs:   vecs,
		levels: make([]uint8, n),
		links:  make([][][]uint32, n),
		locks:  make([]sync.Mutex, n),
		empty:  true,
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, 0x9e3779b97f4a7c15))
	mL := 1 / math.Log(float64(max(cfg.M, 2)))
	for i := range n {
		lvl := int(-math.Log(1-rng.Float64()) * mL)
		lvl = min(lvl, maxLevel-1)
		ix.levels[i] = uint8(lvl)
		ix.links[i] = make([][]uint32, lvl+1)
		for l := 0; l <= lvl; l++ {
			ix.links[i][l] = make([]uint32, 0, ix.maxLinks(l)+1)
		}
	}
	ix.pool.New = func() any { return &searcher{visited: make([]uint32, n)} }
	return ix, nil
}

// Build inserts every row using the given number of goroutines (GOMAXPROCS
// when workers <= 0) and freezes the graph. With one worker the graph is
// fully deterministic for a given seed; with more, the insertion order and
// therefore the exact edges vary between runs, though recall does not (see
// the tests and docs/verified-facts.md).
func Build(vecs *vec.Matrix, cfg Config, workers int) (*Index, error) {
	ix, err := New(vecs, cfg)
	if err != nil {
		return nil, err
	}
	n := vecs.Len()
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if n > 0 {
		ix.Insert(0)
	}
	var next atomic.Int64
	next.Store(1)
	var wg sync.WaitGroup
	for range min(workers, max(n-1, 1)) {
		wg.Go(func() {
			for {
				i := next.Add(1) - 1
				if i >= int64(n) {
					return
				}
				ix.Insert(uint32(i))
			}
		})
	}
	wg.Wait()
	ix.Freeze()
	return ix, nil
}

// Freeze marks the graph read-only so searches skip locking. Insert panics
// afterwards.
func (ix *Index) Freeze() { ix.frozen.Store(true) }

// Len is the number of rows the index was created over.
func (ix *Index) Len() int { return len(ix.levels) }

// Inserted is the number of rows inserted so far.
func (ix *Index) Inserted() int { return int(ix.inserted.Load()) }

func (ix *Index) maxLinks(layer int) int {
	if layer == 0 {
		return 2 * ix.cfg.M
	}
	return ix.cfg.M
}

func (ix *Index) dist(q []float32, id uint32) float32 {
	return -vec.Dot(q, ix.vecs.Row(int(id)))
}

// Insert adds row id to the graph. It is safe to call from many goroutines,
// each with a different id; inserting the same id twice corrupts the graph.
func (ix *Index) Insert(id uint32) {
	if ix.frozen.Load() {
		panic("hnsw: Insert on a frozen index")
	}
	level := int(ix.levels[id])

	ix.epMu.RLock()
	empty, ep, top := ix.empty, ix.entry, ix.top
	ix.epMu.RUnlock()

	exclusive := false
	if empty || level > top {
		ix.epMu.Lock()
		empty, ep, top = ix.empty, ix.entry, ix.top
		if empty {
			ix.entry, ix.top, ix.empty = id, level, false
			ix.epMu.Unlock()
			ix.inserted.Add(1)
			return
		}
		if level > top {
			// Hold the lock for the whole insert, as hnswlib does: other
			// inserts and searches wait at most one insert to see the new
			// top layer, and this happens O(log n) times in a build.
			exclusive = true
		} else {
			ix.epMu.Unlock()
		}
	}

	q := ix.vecs.Row(int(id))
	s := ix.pool.Get().(*searcher)
	defer ix.pool.Put(s)

	cur, curD := ep, ix.dist(q, ep)
	for l := top; l > level; l-- {
		cur, curD = ix.greedy(s, q, cur, curD, l)
	}
	eps := []item{{curD, cur}}
	for l := min(level, top); l >= 0; l-- {
		w := ix.searchLayer(s, q, eps, ix.cfg.EfConstruction, l, int64(id))
		nb := ix.selectNeighbors(w, ix.cfg.M)

		ix.locks[id].Lock()
		own := ix.links[id][l][:0]
		for _, c := range nb {
			own = append(own, c.id)
		}
		ix.links[id][l] = own
		ix.locks[id].Unlock()

		for _, c := range nb {
			ix.addLink(c.id, id, l)
		}
		eps = w
	}

	if exclusive {
		ix.entry, ix.top = id, level
		ix.epMu.Unlock()
	}
	ix.inserted.Add(1)
}

// addLink adds the edge from -> to on layer l, pruning from's list with the
// neighbour-selection heuristic when it is over capacity.
func (ix *Index) addLink(from, to uint32, l int) {
	ix.locks[from].Lock()
	defer ix.locks[from].Unlock()
	lst := ix.links[from][l]
	for _, x := range lst {
		if x == to {
			return
		}
	}
	limit := ix.maxLinks(l)
	if len(lst) < limit {
		ix.links[from][l] = append(lst, to)
		return
	}
	base := ix.vecs.Row(int(from))
	cands := make([]item, 0, len(lst)+1)
	for _, x := range lst {
		cands = append(cands, item{ix.dist(base, x), x})
	}
	cands = append(cands, item{ix.dist(base, to), to})
	sort.Slice(cands, func(i, j int) bool { return cands[i].d < cands[j].d })
	sel := ix.selectNeighbors(cands, limit)
	lst = lst[:0]
	for _, c := range sel {
		lst = append(lst, c.id)
	}
	ix.links[from][l] = lst
}

// selectNeighbors is the paper's heuristic (algorithm 4): walking candidates
// from closest, keep one only if it is closer to the base than to every
// neighbour already kept. This spreads links in different directions instead
// of spending them all on one tight cluster. cands must be sorted by d.
func (ix *Index) selectNeighbors(cands []item, m int) []item {
	if len(cands) <= m {
		return cands
	}
	out := make([]item, 0, m)
	for _, c := range cands {
		if len(out) >= m {
			break
		}
		cv := ix.vecs.Row(int(c.id))
		good := true
		for _, r := range out {
			if ix.dist(cv, r.id) < c.d {
				good = false
				break
			}
		}
		if good {
			out = append(out, c)
		}
	}
	return out
}

// searcher is per-goroutine scratch space, recycled through a sync.Pool so a
// search allocates almost nothing. visited uses generation stamps: a node is
// visited in this search when visited[id] == gen, so it never needs clearing.
type searcher struct {
	visited []uint32
	gen     uint32
	cand    minHeap
	res     maxHeap
	nbuf    []uint32
}

func (s *searcher) next() {
	s.gen++
	if s.gen == 0 {
		clear(s.visited)
		s.gen = 1
	}
}

// neighbors returns node's adjacency list on layer l. Unfrozen, it copies
// the list under the node's lock into s.nbuf, which the caller must finish
// with before the next call.
func (ix *Index) neighbors(s *searcher, node uint32, l int, frozen bool) []uint32 {
	if frozen {
		return ix.links[node][l]
	}
	ix.locks[node].Lock()
	s.nbuf = append(s.nbuf[:0], ix.links[node][l]...)
	ix.locks[node].Unlock()
	return s.nbuf
}

func (ix *Index) greedy(s *searcher, q []float32, cur uint32, curD float32, l int) (uint32, float32) {
	frozen := ix.frozen.Load()
	for changed := true; changed; {
		changed = false
		for _, n := range ix.neighbors(s, cur, l, frozen) {
			if d := ix.dist(q, n); d < curD {
				cur, curD, changed = n, d, true
			}
		}
	}
	return cur, curD
}

// searchLayer is the beam search (algorithm 2) on one layer. It returns up
// to ef items sorted closest first. self, if >= 0, is never returned.
func (ix *Index) searchLayer(s *searcher, q []float32, eps []item, ef, l int, self int64) []item {
	frozen := ix.frozen.Load()
	s.next()
	s.cand, s.res = s.cand[:0], s.res[:0]
	if self >= 0 {
		s.visited[self] = s.gen
	}
	for _, e := range eps {
		if s.visited[e.id] == s.gen {
			continue
		}
		s.visited[e.id] = s.gen
		s.cand.push(e)
		s.res.push(e)
		if len(s.res) > ef {
			s.res.pop()
		}
	}
	for len(s.cand) > 0 {
		c := s.cand.pop()
		if len(s.res) >= ef && c.d > s.res[0].d {
			break
		}
		for _, n := range ix.neighbors(s, c.id, l, frozen) {
			if s.visited[n] == s.gen {
				continue
			}
			s.visited[n] = s.gen
			d := ix.dist(q, n)
			if len(s.res) < ef || d < s.res[0].d {
				s.cand.push(item{d, n})
				s.res.push(item{d, n})
				if len(s.res) > ef {
					s.res.pop()
				}
			}
		}
	}
	out := make([]item, len(s.res))
	for i := len(out) - 1; i >= 0; i-- {
		out[i] = s.res.pop()
	}
	return out
}

// Search returns the k rows with the highest dot product with q, exploring
// max(ef, k) candidates on the bottom layer. Higher ef is slower and closer
// to exact.
func (ix *Index) Search(q []float32, k, ef int) []topk.Result {
	if k <= 0 {
		return nil
	}
	var empty bool
	var ep uint32
	var top int
	if ix.frozen.Load() {
		empty, ep, top = ix.empty, ix.entry, ix.top
	} else {
		ix.epMu.RLock()
		empty, ep, top = ix.empty, ix.entry, ix.top
		ix.epMu.RUnlock()
	}
	if empty {
		return nil
	}
	s := ix.pool.Get().(*searcher)
	defer ix.pool.Put(s)

	cur, curD := ep, ix.dist(q, ep)
	for l := top; l > 0; l-- {
		cur, curD = ix.greedy(s, q, cur, curD, l)
	}
	w := ix.searchLayer(s, q, []item{{curD, cur}}, max(ef, k), 0, -1)
	if len(w) > k {
		w = w[:k]
	}
	out := make([]topk.Result, len(w))
	for i, it := range w {
		out[i] = topk.Result{ID: it.id, Score: -it.d}
	}
	return out
}

// Stats describes the graph shape.
type Stats struct {
	Nodes       int     `json:"nodes"`
	TopLayer    int     `json:"top_layer"`
	Layer0Edges int     `json:"layer0_edges"`
	AvgDegree0  float64 `json:"avg_degree_layer0"`
}

// Stats walks the graph. Call it on a frozen index.
func (ix *Index) Stats() Stats {
	st := Stats{Nodes: ix.Inserted(), TopLayer: ix.top}
	for i := range ix.links {
		st.Layer0Edges += len(ix.links[i][0])
	}
	if st.Nodes > 0 {
		st.AvgDegree0 = float64(st.Layer0Edges) / float64(st.Nodes)
	}
	return st
}
