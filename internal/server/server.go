// Package server exposes an index over HTTP.
//
//	POST /search  {"vector": [...], "k": 10, "ef": 64}
//	GET  /healthz
//
// Each request runs its search on the request goroutine. A semaphore caps
// how many searches run at once (default GOMAXPROCS): past that, more
// goroutines only add scheduling and cache pressure, so extra requests wait
// for a slot until their context is cancelled.
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"runtime"
	"time"

	"github.com/listerineh/vecsearch-go/internal/topk"
)

// Searcher is what the server needs from an index.
type Searcher interface {
	Search(q []float32, k, ef int) []topk.Result
}

// Options configures limits.
type Options struct {
	Dim         int
	IDs         []string // external id per row; row numbers are used when nil
	MaxK        int
	MaxEf       int
	DefaultEf   int
	Concurrency int
}

type Server struct {
	idx  Searcher
	opt  Options
	sem  chan struct{}
	mux  *http.ServeMux
	rows int
}

// New builds the handler.
func New(idx Searcher, rows int, opt Options) *Server {
	if opt.MaxK <= 0 {
		opt.MaxK = 100
	}
	if opt.MaxEf <= 0 {
		opt.MaxEf = 1024
	}
	if opt.DefaultEf <= 0 {
		opt.DefaultEf = 64
	}
	if opt.Concurrency <= 0 {
		opt.Concurrency = runtime.GOMAXPROCS(0)
	}
	s := &Server{idx: idx, opt: opt, sem: make(chan struct{}, opt.Concurrency), mux: http.NewServeMux(), rows: rows}
	s.mux.HandleFunc("POST /search", s.search)
	s.mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "rows": rows, "dim": opt.Dim})
	})
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.mux.ServeHTTP(w, r) }

type searchRequest struct {
	Vector []float32 `json:"vector"`
	K      int       `json:"k"`
	Ef     int       `json:"ef"`
}

type hit struct {
	ID    string  `json:"id"`
	Row   uint32  `json:"row"`
	Score float32 `json:"score"`
}

type searchResponse struct {
	Results []hit   `json:"results"`
	TookUS  float64 `json:"took_us"`
}

func (s *Server) search(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	var req searchRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	if err := s.validate(&req); err != nil {
		writeError(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	if err := s.acquire(r.Context()); err != nil {
		writeError(w, http.StatusServiceUnavailable, "request cancelled while waiting for a search slot")
		return
	}
	t := time.Now()
	res := s.idx.Search(req.Vector, req.K, req.Ef)
	took := time.Since(t)
	<-s.sem

	out := searchResponse{Results: make([]hit, len(res)), TookUS: float64(took.Nanoseconds()) / 1e3}
	for i, h := range res {
		id := fmt.Sprint(h.ID)
		if s.opt.IDs != nil && int(h.ID) < len(s.opt.IDs) {
			id = s.opt.IDs[h.ID]
		}
		out.Results[i] = hit{ID: id, Row: h.ID, Score: h.Score}
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *Server) validate(req *searchRequest) error {
	if len(req.Vector) != s.opt.Dim {
		return fmt.Errorf("vector has %d dimensions, index has %d", len(req.Vector), s.opt.Dim)
	}
	if req.K == 0 {
		req.K = 10
	}
	if req.K < 1 || req.K > s.opt.MaxK {
		return fmt.Errorf("k must be between 1 and %d", s.opt.MaxK)
	}
	if req.Ef == 0 {
		req.Ef = s.opt.DefaultEf
	}
	if req.Ef < 1 || req.Ef > s.opt.MaxEf {
		return fmt.Errorf("ef must be between 1 and %d", s.opt.MaxEf)
	}
	return nil
}

func (s *Server) acquire(ctx context.Context) error {
	select {
	case s.sem <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
