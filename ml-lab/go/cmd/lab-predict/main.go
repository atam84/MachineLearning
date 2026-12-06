// Commande lab-predict : prédiction JSONL avec un modèle linear-model.v1.
//
//	go run ./cmd/lab-predict --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
package main

import (
	"flag"
	"fmt"
	"os"

	"mllab/internal/model"
)

const version = "0.1.0"

func main() {
	fs := flag.NewFlagSet("lab-predict", flag.ContinueOnError)
	modelPath := fs.String("model", "", "fichier linear-model.v1 (JSON), obligatoire")
	inputPath := fs.String("input", "-", "fichier JSONL, ou - pour stdin")
	onError := fs.String("on-error", "fail", "fail : tout ou rien (code 4) ; skip : ignorer les lignes invalides")
	showVersion := fs.Bool("version", false, "afficher la version")
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Usage : lab-predict --model <modele.json> [--input <entrees.jsonl>|-] [--on-error fail|skip]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(os.Args[1:]); err != nil {
		if err == flag.ErrHelp {
			os.Exit(model.ExitOK)
		}
		os.Exit(model.ExitUsage)
	}
	if *showVersion {
		fmt.Println("lab-predict (Go)", version)
		return
	}
	if *modelPath == "" || fs.NArg() > 0 || (*onError != "fail" && *onError != "skip") {
		fs.Usage()
		os.Exit(model.ExitUsage)
	}
	os.Exit(model.Run(model.Options{
		ModelPath: *modelPath,
		InputPath: *inputPath,
		OnError:   *onError,
	}, os.Stdin, os.Stdout, os.Stderr))
}
