// 0c-qsel 把桌面的神經模型（model.onnx）轉成原生推論用的 qsel 檔（internal/neural/qsel）。
//
//	0c-qsel -model select/model.onnx -out select/model.qsel
//
// 打包（scripts/prepare_neural.py）與本機下載模型（0c-update models）用同一份轉檔程式，結果逐位元相同。
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/0c-biggo/0c-ime/internal/neural/qsel"
)

func main() {
	model := flag.String("model", "", "model.onnx")
	out := flag.String("out", "", "輸出的 qsel 檔")
	weights := flag.String("weights", qsel.WeightsF32, "權重存放方式：f32（預設，與舊版輸出逐位元相同）、f16（線性層與嵌入表存成 binary16，檔案約小一半）或 e4（隱藏層線性權重用 -e4-pack 的分塊量化，嵌入表 binary16）")
	lowrank := flag.Bool("lowrank", false, "選字模型的輸出表另拆成低秩部分與冷列（只接 -weights f16）；冷列放在檔尾，讀回時分塊驗證")
	e4pack := flag.String("e4-pack", "", "-weights e4 的 E4 權重包（由 qsel_e4_recipe.py 離線產生）")
	flag.Parse()
	if *model == "" || *out == "" || flag.NArg() > 0 {
		flag.Usage()
		os.Exit(2)
	}
	info, err := qsel.ConvertFileWith(*model, *out, qsel.Options{Weights: *weights, LowRank: *lowrank, E4Pack: *e4pack})
	if err != nil {
		fmt.Fprintln(os.Stderr, "0c-qsel:", err)
		os.Exit(1)
	}
	kind := map[int]string{qsel.KindSelect: "select", qsel.KindPunct: "punct"}[info.Kind]
	fmt.Printf("%s: %s, vocab %d, classes %d, model.onnx %s, data %s\n", filepath.Base(*out), kind, info.Vocab, info.Classes,
		info.SourceSHA256, info.DataSHA256)
}
