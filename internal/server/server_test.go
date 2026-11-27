package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/listerineh/vecsearch-go/internal/dataset"
	"github.com/listerineh/vecsearch-go/internal/hnsw"
	"github.com/listerineh/vecsearch-go/internal/topk"
)

func newTestServer(t *testing.T) (*Server, []float32) {
	t.Helper()
	data := dataset.Clustered(500, 8, 5, 0.3, 1)
	ix, err := hnsw.Build(data, hnsw.DefaultConfig(), 4)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, data.Len())
	for i := range ids {
		ids[i] = "doc-" + string(rune('a'+i%26))
	}
	return New(ix, data.Len(), Options{Dim: 8, IDs: ids}), data.Row(3)
}

func body(v []float32, extra string) string {
	b, _ := json.Marshal(v)
	return `{"vector":` + string(b) + extra + `}`
}

func TestSearchOK(t *testing.T) {
	s, q := newTestServer(t)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/search", strings.NewReader(body(q, `,"k":5`))))
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	var resp searchResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Results) != 5 || resp.Results[0].Row != 3 || resp.Results[0].ID != "doc-d" {
		t.Fatalf("%+v", resp.Results)
	}
}

func TestSearchValidation(t *testing.T) {
	s, q := newTestServer(t)
	cases := map[string]struct {
		body string
		code int
	}{
		"bad json":      {`{"vector":`, http.StatusBadRequest},
		"unknown field": {body(q, `,"top":3`), http.StatusBadRequest},
		"wrong dim":     {`{"vector":[1,2]}`, http.StatusUnprocessableEntity},
		"k too big":     {body(q, `,"k":1000`), http.StatusUnprocessableEntity},
		"negative ef":   {body(q, `,"ef":-1`), http.StatusUnprocessableEntity},
	}
	for name, tc := range cases {
		rec := httptest.NewRecorder()
		s.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/search", strings.NewReader(tc.body)))
		if rec.Code != tc.code {
			t.Errorf("%s: status %d want %d (%s)", name, rec.Code, tc.code, rec.Body)
		}
	}
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/search", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("GET /search: %d", rec.Code)
	}
}

func TestConcurrentRequests(t *testing.T) {
	s, q := newTestServer(t)
	srv := httptest.NewServer(s)
	defer srv.Close()
	var wg sync.WaitGroup
	for range 32 {
		wg.Go(func() {
			resp, err := http.Post(srv.URL+"/search", "application/json", strings.NewReader(body(q, "")))
			if err != nil {
				t.Error(err)
				return
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("status %d", resp.StatusCode)
			}
		})
	}
	wg.Wait()
}

type blocking struct{ release chan struct{} }

func (b blocking) Search([]float32, int, int) []topk.Result { <-b.release; return nil }

// With every slot taken, a request whose context ends gets 503 instead of
// queueing forever.
func TestSaturatedServerHonoursCancellation(t *testing.T) {
	b := blocking{release: make(chan struct{})}
	s := New(b, 1, Options{Dim: 1, Concurrency: 1})
	go s.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/search", strings.NewReader(`{"vector":[1]}`)))
	time.Sleep(20 * time.Millisecond)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/search", strings.NewReader(`{"vector":[1]}`)).WithContext(ctx)
	s.ServeHTTP(rec, req)
	close(b.release)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("status %d", rec.Code)
	}
}

func TestHealthz(t *testing.T) {
	s, _ := newTestServer(t)
	rec := httptest.NewRecorder()
	s.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"rows":500`) {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}
