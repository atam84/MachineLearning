package model

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"sort"
	"time"
)

// Codes de sortie communs aux CLI Python, Go et Rust (voir docs/GUIDE.md).
const (
	ExitOK    = 0
	ExitUsage = 2
	ExitModel = 3
	ExitInput = 4
)

// Options de la commande predict.
type Options struct {
	ModelPath string
	InputPath string // "-" pour stdin
	OnError   string // "fail" ou "skip"
}

// logEvent écrit un événement JSONL : ts, level, step, event, puis les autres champs triés.
func logEvent(w io.Writer, level, event string, fields map[string]any) {
	var buf bytes.Buffer
	write := func(key string, value any) {
		if buf.Len() > 0 {
			buf.WriteByte(',')
		}
		k, _ := json.Marshal(key)
		var v bytes.Buffer
		enc := json.NewEncoder(&v)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(value)
		buf.Write(k)
		buf.WriteByte(':')
		buf.Write(bytes.TrimRight(v.Bytes(), "\n"))
	}
	write("ts", time.Now().UTC().Format("2006-01-02T15:04:05Z"))
	write("level", level)
	write("step", "predict")
	write("event", event)
	keys := make([]string, 0, len(fields))
	for k := range fields {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		write(k, fields[k])
	}
	_, _ = w.Write([]byte("{" + buf.String() + "}\n"))
}

// Run exécute predict : prédictions JSONL sur stdout, journal JSONL sur stderr.
// En mode "fail", tout ou rien : rien n'est écrit sur stdout si une ligne est invalide.
func Run(opts Options, stdin io.Reader, stdout, stderr io.Writer) int {
	started := time.Now()
	elapsed := func() int64 { return time.Since(started).Milliseconds() }

	m, err := LoadModel(opts.ModelPath)
	if err != nil {
		logEvent(stderr, "ERROR", "model_invalid", map[string]any{"model": opts.ModelPath, "message": err.Error()})
		return ExitModel
	}

	var in io.Reader = stdin
	if opts.InputPath != "-" {
		f, err := os.Open(opts.InputPath)
		if err != nil {
			logEvent(stderr, "ERROR", "input_unreadable", map[string]any{"input": opts.InputPath, "message": err.Error()})
			return ExitInput
		}
		defer f.Close()
		in = f
	}

	out := bufio.NewWriter(stdout)
	defer out.Flush()
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)

	reader := bufio.NewReader(in)
	var buffered []*Prediction
	accepted, rejected, lineNo := 0, 0, 0
	for {
		line, readErr := reader.ReadBytes('\n')
		if len(line) > 0 {
			lineNo++
			if lineNo == 1 {
				line = bytes.TrimPrefix(line, []byte("\xef\xbb\xbf"))
			}
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) > 0 {
				pred, ierr := m.PredictLine(trimmed)
				if ierr != nil {
					rejected++
					level := "WARN"
					if opts.OnError == "fail" {
						level = "ERROR"
					}
					var id any
					if ierr.RecordID != nil {
						id = *ierr.RecordID
					}
					logEvent(stderr, level, "input_rejected", map[string]any{
						"line": lineNo, "id": id, "code": ierr.Code, "message": ierr.Message,
					})
					if opts.OnError == "fail" {
						logEvent(stderr, "ERROR", "predict_failed", map[string]any{
							"model_id": m.ModelID, "accepted": accepted, "rejected": rejected, "duration_ms": elapsed(),
						})
						return ExitInput
					}
				} else {
					accepted++
					if opts.OnError == "skip" {
						_ = enc.Encode(pred)
					} else {
						buffered = append(buffered, pred)
					}
				}
			}
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) {
				logEvent(stderr, "ERROR", "input_unreadable", map[string]any{"input": opts.InputPath, "message": readErr.Error()})
				return ExitInput
			}
			break
		}
	}
	for _, p := range buffered {
		_ = enc.Encode(p)
	}
	if err := out.Flush(); err != nil {
		logEvent(stderr, "ERROR", "output_failed", map[string]any{"message": err.Error()})
		return 1
	}
	logEvent(stderr, "INFO", "predict_complete", map[string]any{
		"model_id": m.ModelID, "accepted": accepted, "rejected": rejected, "duration_ms": elapsed(),
	})
	return ExitOK
}
