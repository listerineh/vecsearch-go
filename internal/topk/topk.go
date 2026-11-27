// Package topk keeps the k highest-scoring results seen so far.
package topk

import "sort"

// Result is a row id and its similarity to the query (higher is closer).
type Result struct {
	ID    uint32  `json:"id"`
	Score float32 `json:"score"`
}

// Heap is a bounded min-heap on Score: the root is the worst of the k kept
// results, so a new candidate only needs one comparison to be rejected.
type Heap struct {
	k     int
	items []Result
}

// New returns a heap that keeps at most k results.
func New(k int) *Heap {
	return &Heap{k: k, items: make([]Result, 0, k)}
}

// Reset empties the heap and sets a new k, reusing the buffer.
func (h *Heap) Reset(k int) {
	h.k = k
	h.items = h.items[:0]
}

// Len is the number of kept results.
func (h *Heap) Len() int { return len(h.items) }

// Worst is the lowest kept score; only meaningful when Len() == k.
func (h *Heap) Worst() float32 { return h.items[0].Score }

// Full reports whether k results are kept.
func (h *Heap) Full() bool { return len(h.items) >= h.k }

// Push offers a result. It is kept if fewer than k results are held or it
// beats the worst one.
func (h *Heap) Push(id uint32, score float32) {
	if h.k <= 0 {
		return
	}
	if len(h.items) < h.k {
		h.items = append(h.items, Result{id, score})
		h.up(len(h.items) - 1)
		return
	}
	if score <= h.items[0].Score {
		return
	}
	h.items[0] = Result{id, score}
	h.down(0)
}

// Sorted returns the kept results best first, ties broken by lower id so the
// order is deterministic.
func (h *Heap) Sorted() []Result {
	out := make([]Result, len(h.items))
	copy(out, h.items)
	SortResults(out)
	return out
}

// SortResults orders results best first, then by id.
func SortResults(r []Result) {
	sort.Slice(r, func(i, j int) bool {
		if r[i].Score != r[j].Score {
			return r[i].Score > r[j].Score
		}
		return r[i].ID < r[j].ID
	})
}

// Merge combines per-shard result lists into the global top k.
func Merge(k int, lists ...[]Result) []Result {
	h := New(k)
	for _, l := range lists {
		for _, r := range l {
			h.Push(r.ID, r.Score)
		}
	}
	return h.Sorted()
}

func less(a, b Result) bool {
	if a.Score != b.Score {
		return a.Score < b.Score
	}
	return a.ID > b.ID
}

func (h *Heap) up(i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !less(h.items[i], h.items[p]) {
			return
		}
		h.items[i], h.items[p] = h.items[p], h.items[i]
		i = p
	}
}

func (h *Heap) down(i int) {
	n := len(h.items)
	for {
		l := 2*i + 1
		if l >= n {
			return
		}
		m := l
		if r := l + 1; r < n && less(h.items[r], h.items[l]) {
			m = r
		}
		if !less(h.items[m], h.items[i]) {
			return
		}
		h.items[i], h.items[m] = h.items[m], h.items[i]
		i = m
	}
}
