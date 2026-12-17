package parquet

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// planTarget builds a refineTarget over a synthetic sorted key space
// [minKey, maxKey] with numRows rows spread uniformly, and cut functions
// rounded to pageRows-page boundaries (pageRows == 1 gives exact cuts).
func planTarget(name string, minKey, maxKey, numRows, pageRows int64) refineTarget {
	rg := &namedTestRowGroup{name: name, numRows: numRows}
	keyOf := func(row int64) int64 {
		if numRows == 1 {
			return minKey
		}
		return minKey + row*(maxKey-minKey)/(numRows-1)
	}
	// exactCutAbove: smallest row such that all rows >= it have key > k.
	exactCutAbove := func(k int64) int64 {
		row := int64(0)
		for row < numRows && keyOf(row) <= k {
			row++
		}
		return row
	}
	// exactCutBelow: largest row such that all rows < it have key < k.
	exactCutBelow := func(k int64) int64 {
		row := int64(0)
		for row < numRows && keyOf(row) < k {
			row++
		}
		return row
	}
	return refineTarget{
		rowGroup: rg,
		minRow:   Row{ValueOf(minKey).Level(0, 0, 0)},
		maxRow:   Row{ValueOf(maxKey).Level(0, 0, 0)},
		numRows:  numRows,
		cutAbove: func(key Row) int64 {
			// Page rounding pushes the boundary page's rows below the cut...
			// no: cutAbove keeps the page containing the key BELOW the cut,
			// i.e. rounds UP to the page end.
			row := exactCutAbove(key[0].Int64())
			return min(((row+pageRows-1)/pageRows)*pageRows, numRows)
		},
		cutBelow: func(key Row) int64 {
			// cutBelow keeps the page containing the key AT OR ABOVE the cut,
			// i.e. rounds DOWN to the page start.
			row := exactCutBelow(key[0].Int64())
			return (row / pageRows) * pageRows
		},
	}
}

// namedTestRowGroup is a placeholder RowGroup carrying an identity; the
// planner only reads NumRows and stores the reference.
type namedTestRowGroup struct {
	name    string
	numRows int64
}

func (g *namedTestRowGroup) NumRows() int64                  { return g.numRows }
func (g *namedTestRowGroup) ColumnChunks() []ColumnChunk     { return nil }
func (g *namedTestRowGroup) Schema() *Schema                 { return nil }
func (g *namedTestRowGroup) SortingColumns() []SortingColumn { return nil }
func (g *namedTestRowGroup) Rows() Rows                      { return nil }

// describePlan renders a plan compactly for assertions, e.g.
// "A[0:5000) M(A[5000:10000) B) C".
func describePlan(plan []RowGroup) string {
	var describe func(rg RowGroup) string
	describe = func(rg RowGroup) string {
		switch g := rg.(type) {
		case *namedTestRowGroup:
			return g.name
		case *rowRangeRowGroup:
			base := describe(g.base)
			return fmt.Sprintf("%s[%d:%d)", base, g.off, g.off+g.length)
		case *testMergedGroup:
			s := "M("
			for i, p := range g.parts {
				if i > 0 {
					s += " "
				}
				s += describe(p)
			}
			return s + ")"
		default:
			return fmt.Sprintf("%T", rg)
		}
	}
	out := ""
	for i, rg := range plan {
		if i > 0 {
			out += " "
		}
		out += describe(rg)
	}
	return out
}

type testMergedGroup struct {
	namedTestRowGroup
	parts []RowGroup
}

func testMakeMerged(parts []RowGroup) RowGroup {
	return &testMergedGroup{parts: parts}
}

func testCompareRows(a, b Row) int {
	switch {
	case a[0].Int64() < b[0].Int64():
		return -1
	case a[0].Int64() > b[0].Int64():
		return +1
	default:
		return 0
	}
}

func TestRefineSegmentPlan(t *testing.T) {
	// Row groups: 10_000 rows each, uniform keys, exact cuts (pageRows=1)
	// unless stated. Keys chosen so overlaps are a small fraction.
	tests := []struct {
		name    string
		targets []refineTarget
		want    string
	}{
		{
			// A: keys [0, 9999], B: keys [9000, 18999] — boundary overlap.
			// A alone below 9000 (rows [0:9000)), overlap [9000,9999],
			// B alone above 9999.
			name: "two_boundary_overlap",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 10000, 1),
				planTarget("B", 9000, 18999, 10000, 1),
			},
			want: "A[0:9000) M(A[9000:10000) B[0:1000)) B[1000:10000)",
		},
		{
			// Chain: A [0,9999], B [9000,18999], C [18000,27999].
			name: "chain_of_three",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 10000, 1),
				planTarget("B", 9000, 18999, 10000, 1),
				planTarget("C", 18000, 27999, 10000, 1),
			},
			want: "A[0:9000) M(A[9000:10000) B[0:1000)) B[1000:9000) M(B[9000:10000) C[0:1000)) C[1000:10000)",
		},
		{
			// Full containment: B inside A. A is lone on both sides.
			name: "containment",
			targets: []refineTarget{
				planTarget("A", 0, 99990, 10000, 1),
				planTarget("B", 40000, 60000, 5000, 1),
			},
			want: "A[0:4000) M(A[4000:6001) B) A[6001:10000)",
		},
		{
			// Identical ranges: fully overlapping, nothing to refine.
			name: "identical",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 10000, 1),
				planTarget("B", 0, 9999, 10000, 1),
			},
			want: "", // nil plan
		},
		{
			// Overlap leaves lone stretches below the floor: no refinement.
			name: "tiny_lone_stretches",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 1500, 1),    // ~6.7 keys/row
				planTarget("B", 500, 10499, 1500, 1), // A alone in [0,500): ~75 rows < floor
			},
			want: "",
		},
		{
			// Cut functions unavailable on B: only A's stretches slice.
			name: "unavailable_cuts",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 10000, 1),
				func() refineTarget {
					t := planTarget("B", 9000, 18999, 10000, 1)
					t.cutAbove = nil
					t.cutBelow = nil
					return t
				}(),
			},
			want: "A[0:9000) M(A[9000:10000) B)",
		},
		{
			// Page-rounded cuts (1000-row pages): boundaries snap so that the
			// boundary pages stay in the merged region.
			name: "page_rounded",
			targets: []refineTarget{
				planTarget("A", 0, 9999, 10000, 1000),
				planTarget("B", 9000, 18999, 10000, 1000),
			},
			want: "A[0:9000) M(A[9000:10000) B[0:1000)) B[1000:10000)",
		},
		{
			// Touching ranges (A.max == B.min): treated as overlapping; both
			// boundary regions merge around the shared key.
			name: "touching",
			targets: []refineTarget{
				planTarget("A", 0, 10000, 10001, 1),
				planTarget("B", 10000, 20000, 10001, 1),
			},
			want: "A[0:10000) M(A[10000:10001) B[0:1)) B[1:10001)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plan := refineSegment(tt.targets, testCompareRows, testMakeMerged)
			got := describePlan(plan)
			if got != tt.want {
				t.Fatalf("plan mismatch:\ngot  %q\nwant %q", got, tt.want)
			}
		})
	}
}

// refineOracleRow carries a sort key and provenance (source file, position).
type refineOracleRow struct {
	Key int64  `parquet:"key"`
	Src string `parquet:"src"`
}

// TestMergeRefinementOracle verifies that refined merge plans produce the same
// rows as the unrefined merge: identical multiset (checked via provenance),
// globally sorted by key, and stable within each source (each file's rows
// appear in their original relative order). The interleaving of equal keys
// across files is implementation-defined and not compared.
func TestMergeRefinementOracle(t *testing.T) {
	newFile := func(t *testing.T, src string, keys []int64) *File {
		rows := make([]refineOracleRow, len(keys))
		for i, k := range keys {
			rows[i] = refineOracleRow{Key: k, Src: fmt.Sprintf("%s-%d", src, i)}
		}
		var buf bytes.Buffer
		w := NewGenericWriter[refineOracleRow](&buf,
			SortingWriterConfig(SortingColumns(Ascending("key"))),
			PageBufferSize(512), // small pages: fine-grained cuts
		)
		if _, err := w.Write(rows); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		f, err := OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}

	seqKeys := func(start, n, dupEvery int64) []int64 {
		keys := make([]int64, n)
		for i := range keys {
			keys[i] = start + int64(i)
			if dupEvery > 0 && int64(i)%dupEvery == 0 && i > 0 {
				keys[i] = keys[i-1] // duplicate across adjacent rows
			}
		}
		return keys
	}

	scenarios := []struct {
		name       string
		files      map[string][]int64
		wantRefine bool
	}{
		{
			name: "chain_boundary_overlap",
			files: map[string][]int64{
				"a": seqKeys(0, 5000, 0),
				"b": seqKeys(4800, 5000, 0),
				"c": seqKeys(9600, 5000, 0),
			},
			wantRefine: true,
		},
		{
			name: "containment",
			files: map[string][]int64{
				"outer": seqKeys(0, 8000, 0),
				"inner": seqKeys(3000, 2000, 0),
			},
			wantRefine: true,
		},
		{
			name: "duplicates_at_boundaries",
			files: map[string][]int64{
				"a": append(seqKeys(0, 4000, 7), 4000, 4000, 4000),
				"b": append([]int64{4000, 4000}, seqKeys(4001, 4000, 5)...),
			},
			wantRefine: true,
		},
		{
			name: "full_overlap_no_refinement",
			files: map[string][]int64{
				"a": seqKeys(0, 3000, 0),
				"b": seqKeys(1, 3000, 0),
			},
			wantRefine: false,
		},
	}

	for _, sc := range scenarios {
		t.Run(sc.name, func(t *testing.T) {
			var rowGroups []RowGroup
			for _, name := range slices.Sorted(maps.Keys(sc.files)) {
				rowGroups = append(rowGroups, newFile(t, name, sc.files[name]).RowGroups()[0])
			}

			merge := func(refine bool) (RowGroup, []refineOracleRow) {
				defer func(prev bool) { disableMergeRefinement = prev }(disableMergeRefinement)
				disableMergeRefinement = !refine
				m, err := MergeRowGroups(rowGroups, SortingRowGroupConfig(SortingColumns(Ascending("key"))))
				if err != nil {
					t.Fatal(err)
				}
				rows := m.Rows()
				defer rows.Close()
				var out []refineOracleRow
				buf := make([]Row, 97)
				for {
					n, err := rows.ReadRows(buf)
					for _, row := range buf[:n] {
						out = append(out, refineOracleRow{Key: row[0].Int64(), Src: row[1].String()})
					}
					if err == io.EOF {
						break
					}
					if err != nil {
						t.Fatal(err)
					}
					if n == 0 {
						t.Fatal("no progress")
					}
				}
				return m, out
			}

			refinedGroup, refined := merge(true)
			_, reference := merge(false)

			// Structure: refinement fired (or not) as expected.
			hasRange := false
			if seg, ok := refinedGroup.(*sortedSegmentRowGroup); ok {
				for _, s := range seg.segments {
					if _, ok := s.(*rowRangeRowGroup); ok {
						hasRange = true
					}
				}
			}
			if hasRange != sc.wantRefine {
				t.Fatalf("refinement fired = %v, want %v (merged type %T)", hasRange, sc.wantRefine, refinedGroup)
			}

			// Same number of rows, globally sorted.
			if len(refined) != len(reference) {
				t.Fatalf("refined %d rows, reference %d", len(refined), len(reference))
			}
			for i := 1; i < len(refined); i++ {
				if refined[i].Key < refined[i-1].Key {
					t.Fatalf("refined output not sorted at %d: %d < %d", i, refined[i].Key, refined[i-1].Key)
				}
			}

			// Multiset equality via provenance.
			seen := make(map[refineOracleRow]int, len(reference))
			for _, r := range reference {
				seen[r]++
			}
			for _, r := range refined {
				seen[r]--
				if seen[r] < 0 {
					t.Fatalf("row %+v appears more times in refined than reference", r)
				}
			}

			// Per-source stability: each file's rows appear in original order.
			lastPos := make(map[string]int)
			for _, r := range refined {
				sep := strings.LastIndexByte(r.Src, '-')
				src := r.Src[:sep]
				pos, err := strconv.Atoi(r.Src[sep+1:])
				if err != nil {
					t.Fatalf("bad provenance %q: %v", r.Src, err)
				}
				if last, ok := lastPos[src]; ok && pos < last {
					t.Fatalf("source %q rows out of order: position %d after %d", src, pos, last)
				}
				lastPos[src] = pos
			}
		})
	}
}

// TestMergeRefinementSkippedWithDedup verifies that DropDuplicatedRows disables
// refinement (which duplicate of an equal-key run survives depends on tie
// interleaving, which refinement does not preserve) while deduplication remains
// correct.
func TestMergeRefinementSkippedWithDedup(t *testing.T) {
	newFile := func(keys []int64) *File {
		rows := make([]refineOracleRow, len(keys))
		for i, k := range keys {
			rows[i] = refineOracleRow{Key: k, Src: fmt.Sprintf("s-%d", i)}
		}
		var buf bytes.Buffer
		w := NewGenericWriter[refineOracleRow](&buf,
			SortingWriterConfig(SortingColumns(Ascending("key"))), PageBufferSize(512))
		if _, err := w.Write(rows); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		f, err := OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}

	keysA := make([]int64, 5000)
	keysB := make([]int64, 5000)
	for i := range keysA {
		keysA[i] = int64(i)
		keysB[i] = int64(i + 4500) // overlap [4500, 4999] with duplicates
	}
	fa, fb := newFile(keysA), newFile(keysB)

	m, err := MergeRowGroups(
		[]RowGroup{fa.RowGroups()[0], fb.RowGroups()[0]},
		SortingRowGroupConfig(SortingColumns(Ascending("key")), DropDuplicatedRows(true)),
	)
	if err != nil {
		t.Fatal(err)
	}
	if seg, ok := m.(*sortedSegmentRowGroup); ok {
		for _, s := range seg.segments {
			if _, isRange := s.(*rowRangeRowGroup); isRange {
				t.Fatal("refinement must not fire when dropping duplicated rows")
			}
		}
	}

	rows := m.Rows()
	defer rows.Close()
	var keys []int64
	buf := make([]Row, 64)
	for {
		n, err := rows.ReadRows(buf)
		for _, row := range buf[:n] {
			keys = append(keys, row[0].Int64())
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	// Deduplicated union of [0,4999] and [4500,9499] is [0,9499].
	if len(keys) != 9500 {
		t.Fatalf("deduplicated to %d rows, want 9500", len(keys))
	}
	for i, k := range keys {
		if k != int64(i) {
			t.Fatalf("key %d at position %d", k, i)
		}
	}
}

// refineWriteRow includes a repeated column so bloom sizing must handle
// inexact range-view value counts.
type refineWriteRow struct {
	Key  int64   `parquet:"key"`
	Src  string  `parquet:"src"`
	List []int32 `parquet:"list,list"`
}

// TestMergeRefinementWrite writes refined merges through WriteRowGroup and
// verifies that the streamed regions take the column-oriented fast paths, that
// the output matches the row-path reference, and that a bloom filter on a
// repeated column is built exactly despite range views only knowing an upper
// bound of their value count.
func TestMergeRefinementWrite(t *testing.T) {
	newFile := func(src string, start, n int64) *File {
		rows := make([]refineWriteRow, n)
		for i := range rows {
			rows[i] = refineWriteRow{Key: start + int64(i), Src: fmt.Sprintf("%s-%d", src, i)}
			for j := range int(start+int64(i)) % 3 {
				rows[i].List = append(rows[i].List, int32(j))
			}
		}
		var buf bytes.Buffer
		w := NewGenericWriter[refineWriteRow](&buf,
			SortingWriterConfig(SortingColumns(Ascending("key"))), PageBufferSize(512))
		if _, err := w.Write(rows); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		f, err := OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}

	// Chain with ~4% boundary overlaps.
	files := []*File{
		newFile("a", 0, 5000),
		newFile("b", 4800, 5000),
		newFile("c", 9600, 5000),
	}

	write := func(refine bool, opts ...WriterOption) ([]byte, int64) {
		defer func(prev bool) { disableMergeRefinement = prev }(disableMergeRefinement)
		disableMergeRefinement = !refine
		rgs := make([]RowGroup, len(files))
		for i, f := range files {
			rgs[i] = f.RowGroups()[0]
		}
		m, err := MergeRowGroups(rgs,
			&RowGroupConfig{Schema: rgs[0].Schema()},
			SortingRowGroupConfig(SortingColumns(Ascending("key"))),
		)
		if err != nil {
			t.Fatal(err)
		}
		var dst bytes.Buffer
		opts = append(opts, SortingWriterConfig(SortingColumns(Ascending("key"))))
		w := NewGenericWriter[refineWriteRow](&dst, opts...)
		before := reencodePathCounter.Load()
		if _, err := w.WriteRowGroup(m); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		return dst.Bytes(), reencodePathCounter.Load() - before
	}

	refined, l3 := write(true)
	reference, _ := write(false)

	if l3 == 0 {
		t.Fatal("expected refined merge to take the column-oriented fast path for streamed regions")
	}

	readAll := func(b []byte) []refineWriteRow {
		r := NewGenericReader[refineWriteRow](bytes.NewReader(b))
		defer r.Close()
		out := make([]refineWriteRow, 16000)
		n, _ := r.Read(out)
		return out[:n]
	}
	gotR := readAll(refined)
	gotRef := readAll(reference)
	if len(gotR) != len(gotRef) {
		t.Fatalf("refined write has %d rows, reference %d", len(gotR), len(gotRef))
	}
	for i := 1; i < len(gotR); i++ {
		if gotR[i].Key < gotR[i-1].Key {
			t.Fatalf("refined write output not sorted at %d", i)
		}
	}

	t.Run("bloom_on_repeated_column", func(t *testing.T) {
		out, _ := write(true, BloomFilters(SplitBlockFilter(10, "list", "list", "element")))
		f, err := OpenFile(bytes.NewReader(out), int64(len(out)))
		if err != nil {
			t.Fatal(err)
		}
		checked := 0
		for _, rg := range f.RowGroups() {
			var listChunk ColumnChunk
			for _, c := range rg.ColumnChunks() {
				if c.Type().Kind() == Int32 {
					listChunk = c
				}
			}
			bf := listChunk.BloomFilter()
			if bf == nil {
				continue // row groups whose column had no filter written
			}
			ok, err := bf.Check(ValueOf(int32(0)))
			if err != nil {
				t.Fatal(err)
			}
			if !ok {
				t.Fatal("bloom filter misses value 0, present in every non-empty list")
			}
			checked++
		}
		if checked == 0 {
			t.Fatal("no bloom filters found in refined output")
		}
	})
}

func benchmarkMergeRefinement(b *testing.B, mode string, refine bool, write bool) {
	const numFiles, rowsPerFile = 8, 20_000
	files := make([]*File, numFiles)
	for i := range files {
		var start int64
		switch mode {
		case "chain": // ~2% boundary overlap with the next file
			start = int64(i) * (rowsPerFile - rowsPerFile/50)
		case "full_overlap":
			start = int64(i) // all files cover ~the same range
		case "slivers": // ~50% overlap: lone stretches straddle the floor
			start = int64(i) * rowsPerFile / 2
		}
		rows := make([]benchRow, rowsPerFile)
		for j := range rows {
			id := start + int64(j)
			rows[j] = benchRow{ID: id, Name: fmt.Sprintf("c%d", id%32), Email: fmt.Sprintf("u%d@x.com", id), Score: float64(id), Flag: id%2 == 0, Count: int32(id % 1000)}
		}
		var buf bytes.Buffer
		w := NewGenericWriter[benchRow](&buf, SortingWriterConfig(SortingColumns(Ascending("id"))), PageBufferSize(4096))
		if _, err := w.Write(rows); err != nil {
			b.Fatal(err)
		}
		if err := w.Close(); err != nil {
			b.Fatal(err)
		}
		f, err := OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			b.Fatal(err)
		}
		files[i] = f
	}

	defer func(prev bool) { disableMergeRefinement = prev }(disableMergeRefinement)
	disableMergeRefinement = !refine

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		rgs := make([]RowGroup, numFiles)
		for i, f := range files {
			rgs[i] = f.RowGroups()[0]
		}
		m, err := MergeRowGroups(rgs,
			&RowGroupConfig{Schema: rgs[0].Schema()},
			SortingRowGroupConfig(SortingColumns(Ascending("id"))),
		)
		if err != nil {
			b.Fatal(err)
		}
		if write {
			w := NewGenericWriter[benchRow](io.Discard, SortingWriterConfig(SortingColumns(Ascending("id"))))
			if _, err := w.WriteRowGroup(m); err != nil {
				b.Fatal(err)
			}
			if err := w.Close(); err != nil {
				b.Fatal(err)
			}
		} else {
			rows := m.Rows()
			buf := make([]Row, 256)
			for {
				_, err := rows.ReadRows(buf)
				if err == io.EOF {
					break
				}
				if err != nil {
					b.Fatal(err)
				}
			}
			rows.Close()
		}
	}
}

func BenchmarkMergeRefinement(b *testing.B) {
	for _, mode := range []string{"chain", "full_overlap", "slivers"} {
		for _, op := range []string{"read", "write"} {
			write := op == "write"
			b.Run(fmt.Sprintf("%s/%s/refined", mode, op), func(b *testing.B) { benchmarkMergeRefinement(b, mode, true, write) })
			b.Run(fmt.Sprintf("%s/%s/baseline", mode, op), func(b *testing.B) { benchmarkMergeRefinement(b, mode, false, write) })
		}
	}
}

// Embedding FileRowGroup promotes its chunk transparency marker, but
// these rows come from the converted view.
type convertedFileGroup struct {
	*FileRowGroup
	converted RowGroup
}

func (g convertedFileGroup) Schema() *Schema             { return g.converted.Schema() }
func (g convertedFileGroup) ColumnChunks() []ColumnChunk { return g.converted.ColumnChunks() }
func (g convertedFileGroup) Rows() Rows                  { return g.converted.Rows() }

// Present the same page bounds via NewColumnIndex rather than a file index.
type indexedGroup struct{ RowGroup }
type indexedChunk struct{ ColumnChunk }

func (g indexedGroup) ColumnChunks() []ColumnChunk {
	chunks := slices.Clone(g.RowGroup.ColumnChunks())
	for i := range chunks {
		chunks[i] = indexedChunk{chunks[i]}
	}
	return chunks
}

func (c indexedChunk) ColumnIndex() (ColumnIndex, error) {
	idx, err := c.ColumnChunk.ColumnIndex()
	if err != nil {
		return nil, err
	}
	return NewColumnIndex(c.Type().Kind(), idx.(*FileColumnIndex).index), nil
}

type roundTripConversion struct {
	Conversion
	first Conversion
}

func (c roundTripConversion) Convert(rows []Row) (int, error) {
	n, err := c.first.Convert(rows)
	if err != nil {
		return n, err
	}
	return c.Conversion.Convert(rows[:n])
}

type pausingGroup struct{ RowGroup }

type pausingRows struct {
	Rows
	calls int
}

func (g pausingGroup) Rows() Rows { return &pausingRows{Rows: g.RowGroup.Rows()} }

func (r *pausingRows) ReadRows(rows []Row) (int, error) {
	r.calls++
	if r.calls == 2 {
		return 0, nil
	}
	return r.Rows.ReadRows(rows[:min(len(rows), 1)])
}

func TestMergeRefinementConversion(t *testing.T) {
	schema := func(key, payload TimeUnit) *Schema {
		return NewSchema("row", Group{"k": Timestamp(key), "v": Timestamp(payload)})
	}
	target := schema(Microsecond, Microsecond)
	file := func(s *Schema, start int64, n int, value int64, secondary ...SortingColumn) RowGroup {
		t.Helper()
		rows := make([]Row, n)
		payload, _ := s.Lookup("v")
		for i := range rows {
			rows[i] = Row{Int64Value(start+int64(i)).Level(0, 0, 0), Int64Value(value).Level(0, payload.MaxDefinitionLevel, 1)}
		}
		var buf bytes.Buffer
		columns := append([]SortingColumn{Ascending("k")}, secondary...)
		w := NewWriter(&buf, s, PageBufferSize(512), SortingWriterConfig(SortingColumns(columns...)))
		if _, err := w.WriteRows(rows); err != nil {
			t.Fatal(err)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
		f, err := OpenFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		return f.RowGroups()[0]
	}
	merge := func(groups ...RowGroup) RowGroup {
		t.Helper()
		m, err := MergeRowGroups(groups, target)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	a := file(schema(Microsecond, Millisecond), 9000, 4000, 7)
	b := file(target, 10900, 200, 7000)
	c := file(schema(Millisecond, Microsecond), 10, 3, 7000)
	var keys []int64
	for i := int64(9000); i < 13000; i++ {
		keys = append(keys, i)
		if i >= 10900 && i < 11100 {
			keys = append(keys, i)
		}
	}
	checkKeys := func(name string, group RowGroup, want []int64) {
		checkRows := func(t *testing.T, rows []Row) {
			t.Helper()
			if len(rows) != len(want) {
				t.Fatalf("got %d rows, want %d", len(rows), len(want))
			}
			for i, row := range rows {
				if row[0].Int64() != want[i] || row[1].Int64() != 7000 {
					t.Fatalf("row %d: got %v, want key %d and payload 7000", i, row, want[i])
				}
			}
		}
		t.Run(name+"/Rows", func(t *testing.T) { checkRows(t, readRowGroupRows(t, group)) })
		t.Run(name+"/WriteRowGroup", func(t *testing.T) {
			var buf bytes.Buffer
			w := NewWriter(&buf, group.Schema())
			if n, err := w.WriteRowGroup(group); err != nil {
				t.Fatal(err)
			} else if n != int64(len(want)) {
				t.Fatalf("wrote %d rows, want %d", n, len(want))
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			checkRows(t, readAllRows(t, buf.Bytes()))
		})
	}
	check := func(name string, group RowGroup, extra ...int64) {
		want := append(slices.Clone(keys), extra...)
		slices.Sort(want)
		checkKeys(name, group, want)
	}
	// A temporary empty read must not replay the last buffered key.
	checkKeys("pause", merge(c, pausingGroup{file(target, 13000, 3, 7000)}), []int64{10000, 11000, 12000, 13000, 13001, 13002})
	first := merge(a, b)
	check("payload", first)
	check("indexedPayload", merge(indexedGroup{merge(a)}, b))
	// In a heap merge the last input ends at 11099, but the output ends at 12999.
	next := file(target, 12500, 1, 7000)
	check("sameSchema", merge(first, next), 12500)
	check("wrapped", merge(struct{ RowGroup }{first}, next), 12500)
	check("boundary", merge(merge(file(target, 8000, 1, 7000), a, b), next), 8000, 12500)
	check("middle", merge(merge(file(target, 8000, 1, 7000), a, b, file(target, 14000, 1, 7000)), next), 8000, 12500, 14000)
	t.Run("emptyNeighbor", func(t *testing.T) {
		empty := NewRowBuffer[any](target, SortingRowGroupConfig(SortingColumns(Ascending("k"))))
		group := merge(empty, c)
		if _, ok := group.ColumnChunks()[0].(*FileColumnChunk); !ok {
			t.Fatalf("empty input replaced file chunk with %T", group.ColumnChunks()[0])
		}
	})
	check("keyNeighbor", merge(a, b, c), 10000, 11000, 12000)
	conv, err := Convert(target, c.Schema())
	if err != nil {
		t.Fatal(err)
	}
	converted := ConvertRowGroup(c, conv)
	check("custom", merge(a, b, ConvertRowGroup(c, struct{ Conversion }{conv})), 10000, 11000, 12000)
	// The forwarded index and final schema both use microseconds, but
	// rounding through milliseconds changes 8999 to 8000.
	source := NewSchema("row", Group{"k": Timestamp(Microsecond), "v": Optional(Timestamp(Microsecond))})
	raw := file(source, 8999, 1, 7000, Ascending("v"))
	firstStep, err := Convert(c.Schema(), raw.Schema())
	if err != nil {
		t.Fatal(err)
	}
	rounded := ConvertRowGroup(raw, roundTripConversion{conv, firstStep})
	check("forwarded", merge(a, b, struct{ RowGroup }{rounded}, file(target, 8500, 1, 7000)), 8000, 8500)
	checkKeys("indexed", merge(indexedGroup{rounded}, file(target, 8500, 1, 7000, Ascending("v"))), []int64{8000, 8500})
	negative := ConvertRowGroup(file(source, -9000, 2, 7000), roundTripConversion{conv, firstStep})
	check("indexedLast", merge(a, b, indexedGroup{negative}, file(target, -8500, 1, 7000)), -9000, -8000, -8500)
	check("embedded", merge(convertedFileGroup{c.(*FileRowGroup), converted}, b, a), 10000, 11000, 12000)
	far := file(a.Schema(), 13000, 1, 7)
	check("embeddedPayload", merge(a, b, &convertedFileGroup{far.(*FileRowGroup), merge(far)}), 13000)

	// A previous merge of converted keys may not have deduplicated them.
	dedup := func(name string, group RowGroup, want []int64) RowGroup {
		t.Helper()
		m, err := MergeRowGroups([]RowGroup{group}, target, SortingRowGroupConfig(SortingColumns(Ascending("k")), DropDuplicatedRows(true)))
		if err != nil {
			t.Fatal(err)
		}
		checkKeys(name, m, want)
		return m
	}
	dedup("sameSchemaDedup", merge(c, c, next), []int64{10000, 11000, 12000, 12500})
	// Deduplication on (k, v) still leaves duplicates on k alone.
	x := file(c.Schema(), 10, 3, 7000, Ascending("v"))
	y := file(c.Schema(), 10, 3, 7001, Ascending("v"))
	pairs, err := MergeRowGroups([]RowGroup{x, y}, target, SortingRowGroupConfig(DropDuplicatedRows(true)))
	if err != nil {
		t.Fatal(err)
	}
	single := dedup("prefixDedup", pairs, []int64{10000, 11000, 12000})
	t.Run("emptyRead", func(t *testing.T) {
		for _, group := range []RowGroup{single, merge(c, b)} {
			rows := group.Rows()
			if n, err := rows.ReadRows(nil); n != 0 || err != nil {
				t.Errorf("ReadRows(nil) = (%d, %v), want (0, nil)", n, err)
			}
			var buf [1]Row
			if n, err := rows.ReadRows(buf[:]); n != 1 || err != nil || buf[0][0].Int64() != 10000 {
				t.Errorf("first read after empty read: %v, %v", buf, err)
			}
			if err := rows.Close(); err != nil {
				t.Fatal(err)
			}
			for _, pos := range []int64{1, 2} {
				if err := rows.SeekToRow(pos); err != io.ErrClosedPipe {
					t.Errorf("SeekToRow(%d) after close = %v, want io.ErrClosedPipe", pos, err)
				}
			}
			if n, err := rows.ReadRows(nil); n != 0 || err != io.EOF {
				t.Fatalf("ReadRows(nil) after close = (%d, %v), want (0, EOF)", n, err)
			}
		}
	})

	t.Run("overflow", func(t *testing.T) {
		const last = math.MaxInt64 / 1000
		bad := file(c.Schema(), last, 2, 7000)
		for _, group := range []RowGroup{merge(bad, next), merge(next, a, bad)} {
			rows := group.Rows()
			defer rows.Close()
			want := group.NumRows() - 1
			buf := make([]Row, 33)
			var count int64
			for {
				n, err := rows.ReadRows(buf)
				count += int64(n)
				if err != nil || n == 0 {
					if count != want || !errors.Is(err, ErrInvalidConversion) {
						t.Errorf("read %d rows: %v, want %d and a conversion error", count, err, want)
					}
					break
				}
			}
			w := NewWriter(io.Discard, target)
			if n, err := w.WriteRowGroup(group); n != want || !errors.Is(err, ErrInvalidConversion) {
				t.Errorf("wrote %d rows: %v, want %d and a conversion error", n, err, want)
			}
			w.Close()
		}
	})
}

type reusingKeyGroup struct{ RowGroup }

type reusingKeyRows struct {
	Rows
	key [1]byte
}

func (g reusingKeyGroup) Rows() Rows { return &reusingKeyRows{Rows: g.RowGroup.Rows()} }

func (r *reusingKeyRows) ReadRows(rows []Row) (int, error) {
	n, err := r.Rows.ReadRows(rows[:min(1, len(rows))])
	if n > 0 {
		r.key[0] = rows[0][0].ByteArray()[0]
		rows[0][0] = ByteArrayValue(r.key[:]).Level(0, 0, 0)
	}
	return n, err
}

func TestMergeDedupBorrowedKeys(t *testing.T) {
	type record struct{ K string }
	group := func(keys string) RowGroup {
		b := NewGenericBuffer[record](SortingRowGroupConfig(SortingColumns(Ascending("K"))))
		for _, key := range keys {
			if _, err := b.Write([]record{{string(key)}}); err != nil {
				t.Fatal(err)
			}
		}
		return reusingKeyGroup{b}
	}
	m, err := MergeRowGroups([]RowGroup{group("abbd"), group("c")})
	if err != nil {
		t.Fatal(err)
	}
	d, err := MergeRowGroups([]RowGroup{m}, SortingRowGroupConfig(DropDuplicatedRows(true)))
	if err != nil {
		t.Fatal(err)
	}
	check := func(rows []Row) {
		t.Helper()
		var keys strings.Builder
		for _, row := range rows {
			keys.Write(row[0].ByteArray())
		}
		if got := keys.String(); got != "abcd" {
			t.Errorf("got %q, want abcd", got)
		}
	}
	check(readRowGroupRows(t, d))
	var buf bytes.Buffer
	w := NewWriter(&buf, d.Schema())
	if _, err := w.WriteRowGroup(d); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	check(readAllRows(t, buf.Bytes()))
}

type probeGroup struct {
	indexedGroup
	readErr, errorOnClose error
	closes                int
}

func (g *probeGroup) Rows() Rows { return &probeRows{g.indexedGroup.Rows(), g} }

type probeRows struct {
	Rows
	group *probeGroup
}

func (r *probeRows) ReadRows(rows []Row) (int, error) {
	if r.group.readErr != nil {
		return 0, r.group.readErr
	}
	return r.Rows.ReadRows(rows)
}
func (r *probeRows) Close() error {
	r.group.closes++
	if err := r.Rows.Close(); err != nil {
		return err
	}
	return r.group.errorOnClose
}

func TestMergePlannerClose(t *testing.T) {
	type record struct{ K int64 }
	columns := []SortingColumn{Ascending("K")}
	file := nullableMergeFile(t, []record{{1}}, columns, 1, false).RowGroups()[0]
	for _, readErr := range []error{nil, io.ErrUnexpectedEOF} {
		g := &probeGroup{indexedGroup: indexedGroup{file}, readErr: readErr, errorOnClose: io.ErrClosedPipe}
		if m, err := MergeRowGroups([]RowGroup{g, file}); m != nil || !errors.Is(err, io.ErrClosedPipe) || g.closes != 1 {
			t.Errorf("read error %v: got group %T, error %v, closes %d; want close error and one close", readErr, m, err, g.closes)
		}
	}
}
