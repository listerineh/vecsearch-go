package vec

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

func naiveDot(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func TestDotMatchesNaive(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 383, 384} {
		a, b := make([]float32, n), make([]float32, n)
		for i := range a {
			a[i], b[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
		}
		if got, want := float64(Dot(a, b)), naiveDot(a, b); math.Abs(got-want) > 1e-4*(1+math.Abs(want)) {
			t.Errorf("n=%d: Dot=%v want %v", n, got, want)
		}
	}
}

func TestNormalize(t *testing.T) {
	v := []float32{3, 4}
	Normalize(v)
	if math.Abs(float64(Dot(v, v))-1) > 1e-6 {
		t.Fatalf("norm %v", Dot(v, v))
	}
	z := []float32{0, 0}
	Normalize(z)
	if z[0] != 0 || z[1] != 0 {
		t.Fatalf("zero vector changed: %v", z)
	}
}

func TestFvecsRoundTrip(t *testing.T) {
	m := NewMatrix(3, 5)
	for i := range m.Data {
		m.Data[i] = float32(i) * 0.5
	}
	var buf bytes.Buffer
	if err := WriteFvecs(&buf, m); err != nil {
		t.Fatal(err)
	}
	if buf.Len() != 3*(4+5*4) {
		t.Fatalf("size %d", buf.Len())
	}
	got, err := ReadFvecs(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if got.Dim != 5 || got.Len() != 3 || got.Row(2)[4] != m.Row(2)[4] {
		t.Fatalf("got dim=%d len=%d", got.Dim, got.Len())
	}
}

func TestReadFvecsErrors(t *testing.T) {
	var buf bytes.Buffer
	_ = WriteFvecs(&buf, NewMatrix(1, 4))
	_ = WriteFvecs(&buf, NewMatrix(1, 3))
	if _, err := ReadFvecs(bytes.NewReader(buf.Bytes())); !errors.Is(err, ErrDim) {
		t.Fatalf("mixed dims: err=%v", err)
	}
	trunc := buf.Bytes()[:10]
	if _, err := ReadFvecs(bytes.NewReader(trunc)); err == nil {
		t.Fatal("truncated file accepted")
	}
	if m, err := ReadFvecs(bytes.NewReader(nil)); err != nil || m.Len() != 0 {
		t.Fatalf("empty: %v %v", m, err)
	}
}

func BenchmarkDot384(b *testing.B) {
	x, y := make([]float32, 384), make([]float32, 384)
	for i := range x {
		x[i], y[i] = float32(i), float32(384-i)
	}
	var s float32
	for b.Loop() {
		s += Dot(x, y)
	}
	_ = s
}
