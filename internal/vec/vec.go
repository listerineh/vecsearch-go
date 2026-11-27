// Package vec holds the dense float32 matrix type, the dot product kernel and
// .fvecs input/output.
package vec

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// Matrix stores N row vectors of length Dim contiguously, so a scan walks
// memory linearly.
type Matrix struct {
	Dim  int
	Data []float32
}

// NewMatrix allocates an n x dim matrix of zeros.
func NewMatrix(n, dim int) *Matrix {
	return &Matrix{Dim: dim, Data: make([]float32, n*dim)}
}

// Len is the number of rows.
func (m *Matrix) Len() int {
	if m.Dim == 0 {
		return 0
	}
	return len(m.Data) / m.Dim
}

// Row returns row i without copying. Callers must not modify it.
func (m *Matrix) Row(i int) []float32 {
	return m.Data[i*m.Dim : (i+1)*m.Dim : (i+1)*m.Dim]
}

// Slice returns rows [from, to) sharing the same backing array.
func (m *Matrix) Slice(from, to int) *Matrix {
	return &Matrix{Dim: m.Dim, Data: m.Data[from*m.Dim : to*m.Dim]}
}

// Dot is the inner product of a and b, which must have the same length. The
// loop is unrolled by eight with independent accumulators so the CPU can keep
// several multiply-adds in flight.
func Dot(a, b []float32) float32 {
	n := len(a)
	b = b[:n]
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	i := 0
	for ; i+8 <= n; i += 8 {
		aa := a[i : i+8 : i+8]
		bb := b[i : i+8 : i+8]
		s0 += aa[0] * bb[0]
		s1 += aa[1] * bb[1]
		s2 += aa[2] * bb[2]
		s3 += aa[3] * bb[3]
		s4 += aa[4] * bb[4]
		s5 += aa[5] * bb[5]
		s6 += aa[6] * bb[6]
		s7 += aa[7] * bb[7]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7)
}

// Normalize scales v to unit L2 norm in place. A zero vector is left alone.
func Normalize(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return
	}
	inv := float32(1 / math.Sqrt(s))
	for i := range v {
		v[i] *= inv
	}
}

// ErrDim is returned when vectors in one file have different lengths.
var ErrDim = errors.New("vec: inconsistent dimension")

// ReadFvecs reads the .fvecs format: per vector a little-endian int32
// dimension followed by that many float32 values.
func ReadFvecs(r io.Reader) (*Matrix, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	m := &Matrix{}
	var hdr [4]byte
	for {
		if _, err := io.ReadFull(br, hdr[:]); err != nil {
			if errors.Is(err, io.EOF) {
				return m, nil
			}
			return nil, fmt.Errorf("vec: read header after %d vectors: %w", m.Len(), err)
		}
		d := int(int32(binary.LittleEndian.Uint32(hdr[:])))
		if d <= 0 || d > 1<<16 {
			return nil, fmt.Errorf("vec: bad dimension %d after %d vectors", d, m.Len())
		}
		if m.Dim == 0 {
			m.Dim = d
		} else if d != m.Dim {
			return nil, fmt.Errorf("%w: %d then %d", ErrDim, m.Dim, d)
		}
		start := len(m.Data)
		m.Data = append(m.Data, make([]float32, d)...)
		if err := binary.Read(br, binary.LittleEndian, m.Data[start:]); err != nil {
			return nil, fmt.Errorf("vec: read vector %d: %w", m.Len()-1, err)
		}
	}
}

// LoadFvecs opens path and reads it with ReadFvecs.
func LoadFvecs(path string) (*Matrix, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadFvecs(f)
}

// WriteFvecs writes m in the .fvecs format.
func WriteFvecs(w io.Writer, m *Matrix) error {
	bw := bufio.NewWriter(w)
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(m.Dim))
	for i := 0; i < m.Len(); i++ {
		if _, err := bw.Write(hdr[:]); err != nil {
			return err
		}
		if err := binary.Write(bw, binary.LittleEndian, m.Row(i)); err != nil {
			return err
		}
	}
	return bw.Flush()
}
