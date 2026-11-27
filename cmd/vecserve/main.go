// Command vecserve loads an .fvecs file, builds an HNSW index on all cores
// and serves it over HTTP until SIGINT or SIGTERM.
//
//	vecserve -corpus data/corpus.fvecs -ids data/corpus.ids -addr :8080
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/listerineh/vecsearch-go/internal/hnsw"
	"github.com/listerineh/vecsearch-go/internal/server"
	"github.com/listerineh/vecsearch-go/internal/vec"
)

func main() {
	corpus := flag.String("corpus", "data/corpus.fvecs", ".fvecs file to index")
	idsPath := flag.String("ids", "", "optional file with one external id per line")
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	m := flag.Int("m", 16, "HNSW M")
	efc := flag.Int("efc", 200, "HNSW efConstruction")
	flag.Parse()
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))

	if err := run(log, *corpus, *idsPath, *addr, hnsw.Config{M: *m, EfConstruction: *efc, Seed: 1}); err != nil {
		log.Error("exit", "err", err)
		os.Exit(1)
	}
}

func run(log *slog.Logger, corpus, idsPath, addr string, cfg hnsw.Config) error {
	data, err := vec.LoadFvecs(corpus)
	if err != nil {
		return err
	}
	var ids []string
	if idsPath != "" {
		b, err := os.ReadFile(idsPath)
		if err != nil {
			return err
		}
		ids = strings.Split(strings.TrimRight(string(b), "\n"), "\n")
		if len(ids) != data.Len() {
			return errors.New("ids file and corpus have different lengths")
		}
	}
	t := time.Now()
	ix, err := hnsw.Build(data, cfg, 0)
	if err != nil {
		return err
	}
	log.Info("index built", "rows", data.Len(), "dim", data.Dim, "seconds", time.Since(t).Seconds())

	srv := &http.Server{
		Addr:              addr,
		Handler:           server.New(ix, data.Len(), server.Options{Dim: data.Dim, IDs: ids}),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	log.Info("listening", "addr", addr)

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	log.Info("shutting down")
	return srv.Shutdown(shutdown)
}
