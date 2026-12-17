package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestReadPages(t *testing.T) {
	p := filepath.Join(t.TempDir(), "pages.tsv")
	os.WriteFile(p, []byte("# pageid\trevid\tsha256\n2672\t94711424\tabc\n21022\n"), 0o644)
	got, err := readPages(p)
	if err != nil || len(got) != 2 || got[0].id != 2672 || got[0].revid != 94711424 || got[0].sha256 != "abc" || got[1].revid != 0 {
		t.Fatalf("got %+v, %v", got, err)
	}
}

func TestKeyIgnoresCaseAndScores(t *testing.T) {
	a := `{"case":"c1","context":"前","reading":["ㄅㄚ"],"candidates":[{"text":"八","log_score":-1},{"text":"巴","log_score":-2}]}`
	b := `{"case":"b9","context":"前","reading":["ㄅㄚ"],"candidates":[{"text":"八","log_score":-5},{"text":"巴","log_score":-6}]}`
	c := `{"case":"c1","reading":["ㄅㄚ"],"candidates":[{"text":"八"},{"text":"巴"}]}`
	_, ka, _ := key([]byte(a))
	_, kb, _ := key([]byte(b))
	_, kc, _ := key([]byte(c))
	if ka != kb || ka == kc {
		t.Fatal("key 應只看前文、讀音、候選文字")
	}
}
