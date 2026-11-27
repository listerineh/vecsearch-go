// Command vecbench measures exact and HNSW search on a dataset: build time
// by worker count, recall@k against exact search by ef, throughput by worker
// count and single-query latency with intra-query sharding.
//
//	vecbench -corpus data/corpus.fvecs -queries data/queries.fvecs
//	vecbench -synthetic 200000 -dim 384
//
// It prints a Markdown report and writes the raw numbers as JSON with -out.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/listerineh/vecsearch-go/internal/dataset"
	"github.com/listerineh/vecsearch-go/internal/flat"
	"github.com/listerineh/vecsearch-go/internal/hnsw"
	"github.com/listerineh/vecsearch-go/internal/topk"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

type report struct {
	Dataset    string        `json:"dataset"`
	Rows       int           `json:"rows"`
	Queries    int           `json:"queries"`
	Dim        int           `json:"dim"`
	K          int           `json:"k"`
	Config     hnsw.Config   `json:"config"`
	Machine    machine       `json:"machine"`
	Date       string        `json:"date_utc"`
	Builds     []buildRow    `json:"builds"`
	Graph      hnsw.Stats    `json:"graph"`
	EfSweep    []efRow       `json:"ef_sweep"`
	Throughput []tputRow     `json:"throughput"`
	Latency    []latencyRow  `json:"latency"`
	Exact      exactBaseline `json:"exact"`
}

type machine struct {
	OS         string `json:"os"`
	Arch       string `json:"arch"`
	CPUs       int    `json:"cpus"`
	GoVersion  string `json:"go"`
	GOMAXPROCS int    `json:"gomaxprocs"`
}

type buildRow struct {
	Workers int     `json:"workers"`
	Seconds float64 `json:"seconds"`
	Speedup float64 `json:"speedup"`
	Recall  float64 `json:"recall_at_ef"`
}

type efRow struct {
	Ef     int     `json:"ef"`
	Recall float64 `json:"recall"`
	QPS1   float64 `json:"qps_one_core"`
}

type tputRow struct {
	Workers   int     `json:"workers"`
	HNSWQPS   float64 `json:"hnsw_qps"`
	HNSWScale float64 `json:"hnsw_speedup"`
	ExactQPS  float64 `json:"exact_qps"`
}

type latencyRow struct {
	Method string  `json:"method"`
	Shards int     `json:"shards"`
	P50us  float64 `json:"p50_us"`
	P99us  float64 `json:"p99_us"`
	Recall float64 `json:"recall"`
}

type exactBaseline struct {
	GroundTruthSeconds float64 `json:"ground_truth_seconds"`
}

func main() {
	corpus := flag.String("corpus", "", ".fvecs file with the indexed vectors")
	queries := flag.String("queries", "", ".fvecs file with the query vectors")
	synthetic := flag.Int("synthetic", 0, "generate this many clustered vectors instead of reading files")
	dim := flag.Int("dim", 384, "dimension of synthetic vectors")
	nq := flag.Int("nq", 1000, "number of synthetic queries")
	spread := flag.Float64("spread", 0.75, "expected noise norm around each synthetic cluster centre")
	k := flag.Int("k", 10, "neighbours per query")
	m := flag.Int("m", 16, "HNSW M")
	efc := flag.Int("efc", 200, "HNSW efConstruction")
	efList := flag.String("ef", "10,16,32,64,128,256", "ef values for the recall sweep")
	efFixed := flag.Int("ef-fixed", 64, "ef used for the build, throughput and latency tables")
	workersList := flag.String("workers", "", "worker counts (default 1,2,4,... up to GOMAXPROCS)")
	shardList := flag.String("shards", "1,2,4,8", "shard counts for the latency table")
	minDur := flag.Duration("min-duration", 2*time.Second, "minimum time per throughput measurement")
	out := flag.String("out", "", "write the JSON report here")
	cpuprofile := flag.String("cpuprofile", "", "write a CPU profile of the whole run here (go tool pprof)")
	flag.Parse()
	if *cpuprofile != "" {
		f, err := os.Create(*cpuprofile)
		if err != nil {
			log.Fatal(err)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			log.Fatal(err)
		}
		defer pprof.StopCPUProfile()
	}

	data, qs, name := load(*corpus, *queries, *synthetic, *dim, *nq, spread)
	cfg := hnsw.Config{M: *m, EfConstruction: *efc, Seed: 1}
	workers := ints(*workersList)
	if len(workers) == 0 {
		for w := 1; w < runtime.GOMAXPROCS(0); w *= 2 {
			workers = append(workers, w)
		}
		workers = append(workers, runtime.GOMAXPROCS(0))
	}
	maxW := slices.Max(workers)

	rep := report{
		Dataset: name, Rows: data.Len(), Queries: qs.Len(), Dim: data.Dim, K: *k, Config: cfg,
		Machine: machine{runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), runtime.Version(), runtime.GOMAXPROCS(0)},
		Date:    time.Now().UTC().Format(time.RFC3339),
	}

	log.Printf("ground truth: exact top-%d for %d queries over %d rows", *k, qs.Len(), data.Len())
	t0 := time.Now()
	truth := flat.BatchSearch(data, qs, *k, maxW)
	rep.Exact.GroundTruthSeconds = time.Since(t0).Seconds()

	var ix *hnsw.Index
	var base float64
	for _, w := range workers {
		t := time.Now()
		built, err := hnsw.Build(data, cfg, w)
		if err != nil {
			log.Fatal(err)
		}
		sec := time.Since(t).Seconds()
		if base == 0 {
			base = sec
		}
		r := dataset.Recall(searchAll(built, qs, *k, *efFixed), truth, *k)
		rep.Builds = append(rep.Builds, buildRow{w, round(sec, 3), round(base/sec, 2), round(r, 4)})
		log.Printf("build workers=%d %.2fs recall=%.4f", w, sec, r)
		ix = built
	}
	rep.Graph = ix.Stats()

	for _, ef := range ints(*efList) {
		res := searchAll(ix, qs, *k, ef)
		qps := throughput(qs, 1, *minDur, func(q []float32) { ix.Search(q, *k, ef) })
		rep.EfSweep = append(rep.EfSweep, efRow{ef, round(dataset.Recall(res, truth, *k), 4), round(qps, 0)})
		log.Printf("ef=%d recall=%.4f qps(1)=%.0f", ef, rep.EfSweep[len(rep.EfSweep)-1].Recall, qps)
	}

	var hBase float64
	for _, w := range workers {
		h := throughput(qs, w, *minDur, func(q []float32) { ix.Search(q, *k, *efFixed) })
		e := throughput(qs, w, *minDur, func(q []float32) { flat.Search(data, q, *k) })
		if hBase == 0 {
			hBase = h
		}
		rep.Throughput = append(rep.Throughput, tputRow{w, round(h, 0), round(h/hBase, 2), round(e, 0)})
		log.Printf("workers=%d hnsw=%.0f qps exact=%.0f qps", w, h, e)
	}

	for _, s := range ints(*shardList) {
		rep.Latency = append(rep.Latency, latency("exact", s, qs, truth, *k, func(q []float32) []topk.Result {
			return flat.SearchParallel(data, q, *k, s)
		}))
	}
	for _, s := range ints(*shardList) {
		sh, err := hnsw.BuildSharded(data, cfg, s, maxW)
		if err != nil {
			log.Fatal(err)
		}
		rep.Latency = append(rep.Latency, latency("hnsw", s, qs, truth, *k, func(q []float32) []topk.Result {
			return sh.Search(q, *k, *efFixed)
		}))
	}

	printMarkdown(rep, *efFixed)
	if *out != "" {
		b, _ := json.MarshalIndent(rep, "", "  ")
		if err := os.WriteFile(*out, append(b, '\n'), 0o644); err != nil {
			log.Fatal(err)
		}
		log.Printf("wrote %s", *out)
	}
}

func load(corpus, queries string, synthetic, dim, nq int, spread *float64) (*vec.Matrix, *vec.Matrix, string) {
	if synthetic > 0 {
		c := max(synthetic/200, 10)
		d, q := dataset.Split(synthetic, nq, dim, c, *spread, 1)
		return d, q, fmt.Sprintf("synthetic clustered (%d clusters, noise norm %.2f)", c, *spread)
	}
	if corpus == "" || queries == "" {
		log.Fatal("need -corpus and -queries, or -synthetic N")
	}
	d, err := vec.LoadFvecs(corpus)
	if err != nil {
		log.Fatal(err)
	}
	q, err := vec.LoadFvecs(queries)
	if err != nil {
		log.Fatal(err)
	}
	if d.Dim != q.Dim {
		log.Fatalf("corpus dim %d != queries dim %d", d.Dim, q.Dim)
	}
	return d, q, corpus
}

func searchAll(ix *hnsw.Index, qs *vec.Matrix, k, ef int) [][]topk.Result {
	out := make([][]topk.Result, qs.Len())
	for i := range out {
		out[i] = ix.Search(qs.Row(i), k, ef)
	}
	return out
}

// throughput runs fn over the queries on `workers` goroutines, cycling
// through them, for at least minDur, and returns queries per second.
func throughput(qs *vec.Matrix, workers int, minDur time.Duration, fn func([]float32)) float64 {
	for i := 0; i < min(qs.Len(), 200); i++ { // warm caches and the searcher pool
		fn(qs.Row(i))
	}
	var done atomic.Int64
	var stop atomic.Bool
	var wg sync.WaitGroup
	start := time.Now()
	for w := range workers {
		wg.Go(func() {
			i := w * 7919
			for !stop.Load() {
				fn(qs.Row(i % qs.Len()))
				i++
				done.Add(1)
			}
		})
	}
	time.Sleep(minDur)
	stop.Store(true)
	wg.Wait()
	return float64(done.Load()) / time.Since(start).Seconds()
}

func latency(method string, shards int, qs *vec.Matrix, truth [][]topk.Result, k int, fn func([]float32) []topk.Result) latencyRow {
	for i := 0; i < min(qs.Len(), 100); i++ {
		fn(qs.Row(i))
	}
	lat := make([]float64, qs.Len())
	got := make([][]topk.Result, qs.Len())
	for i := range lat {
		t := time.Now()
		got[i] = fn(qs.Row(i))
		lat[i] = float64(time.Since(t).Nanoseconds()) / 1e3
	}
	slices.Sort(lat)
	row := latencyRow{method, shards, round(pct(lat, 0.50), 1), round(pct(lat, 0.99), 1), round(dataset.Recall(got, truth, k), 4)}
	log.Printf("latency %s shards=%d p50=%.1fus p99=%.1fus", method, shards, row.P50us, row.P99us)
	return row
}

func pct(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	return sorted[min(len(sorted)-1, int(p*float64(len(sorted))))]
}

func ints(s string) []int {
	var out []int
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		v, err := strconv.Atoi(f)
		if err != nil || v <= 0 {
			log.Fatalf("bad integer list %q", s)
		}
		out = append(out, v)
	}
	return out
}

func round(x float64, d int) float64 {
	p := 1.0
	for range d {
		p *= 10
	}
	return float64(int64(x*p+0.5)) / p
}

func printMarkdown(r report, ef int) {
	fmt.Printf("\n## %s\n\n%d rows, %d queries, dim %d, k=%d, M=%d, efConstruction=%d. %s/%s, %d CPUs, %s.\n\n",
		r.Dataset, r.Rows, r.Queries, r.Dim, r.K, r.Config.M, r.Config.EfConstruction,
		r.Machine.OS, r.Machine.Arch, r.Machine.CPUs, r.Machine.GoVersion)
	fmt.Printf("Graph: top layer %d, average layer-0 degree %.1f. Exact ground truth took %.2fs.\n\n", r.Graph.TopLayer, r.Graph.AvgDegree0, r.Exact.GroundTruthSeconds)
	fmt.Printf("### Build\n\n| workers | seconds | speedup | recall@%d (ef=%d) |\n|---|---|---|---|\n", r.K, ef)
	for _, b := range r.Builds {
		fmt.Printf("| %d | %.3f | %.2fx | %.4f |\n", b.Workers, b.Seconds, b.Speedup, b.Recall)
	}
	fmt.Printf("\n### Recall vs ef (one core)\n\n| ef | recall@%d | QPS |\n|---|---|---|\n", r.K)
	for _, e := range r.EfSweep {
		fmt.Printf("| %d | %.4f | %.0f |\n", e.Ef, e.Recall, e.QPS1)
	}
	fmt.Printf("\n### Throughput (ef=%d)\n\n| workers | HNSW QPS | speedup | exact QPS | HNSW / exact |\n|---|---|---|---|---|\n", ef)
	for _, t := range r.Throughput {
		fmt.Printf("| %d | %.0f | %.2fx | %.0f | %.0fx |\n", t.Workers, t.HNSWQPS, t.HNSWScale, t.ExactQPS, t.HNSWQPS/t.ExactQPS)
	}
	fmt.Printf("\n### Single-query latency (sharded, ef=%d)\n\n| method | shards | p50 µs | p99 µs | recall@%d |\n|---|---|---|---|---|\n", ef, r.K)
	for _, l := range r.Latency {
		fmt.Printf("| %s | %d | %.1f | %.1f | %.4f |\n", l.Method, l.Shards, l.P50us, l.P99us, l.Recall)
	}
	fmt.Println()
}
