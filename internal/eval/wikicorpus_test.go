package eval

import (
	"reflect"
	"strings"
	"testing"
)

func TestCorpusChunks(t *testing.T) {
	text := "甲乙丙丁戊己，庚辛。abc 子丑寅卯辰巳午\n甲乙丙丁戊己\n短句\n"
	got, err := CorpusChunks(strings.NewReader(text), 6)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"子丑寅卯辰巳午", "甲乙丙丁戊己"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestCorpusBucket(t *testing.T) {
	for n, want := range map[int]string{2: "short", 4: "short", 5: "mid", 10: "mid", 11: "long", 32: "long"} {
		if got := CorpusBucket(n); got != want {
			t.Errorf("CorpusBucket(%d) = %s, want %s", n, got, want)
		}
	}
}
