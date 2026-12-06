package model

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var fixtures = filepath.Join("..", "..", "..", "fixtures", "linear")

type rejection struct {
	Line int    `json:"line"`
	Code string `json:"code"`
}

type parityCase struct {
	Name     string      `json:"name"`
	Model    string      `json:"model"`
	Input    string      `json:"input"`
	OnError  string      `json:"on_error"`
	ExitCode int         `json:"exit_code"`
	Expected *string     `json:"expected"`
	Rejected []rejection `json:"rejected"`
}

type caseFile struct {
	Tolerance struct {
		Rel float64 `json:"rel"`
		Abs float64 `json:"abs"`
	} `json:"tolerance"`
	Cases []parityCase `json:"cases"`
}

func loadCases(t *testing.T) caseFile {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(fixtures, "cases.json"))
	if err != nil {
		t.Fatalf("lecture de cases.json : %v", err)
	}
	var cf caseFile
	if err := json.Unmarshal(data, &cf); err != nil {
		t.Fatalf("cases.json invalide : %v", err)
	}
	return cf
}

func parseJSONL[T any](t *testing.T, data []byte) []T {
	t.Helper()
	var out []T
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var v T
		if err := json.Unmarshal([]byte(line), &v); err != nil {
			t.Fatalf("ligne JSONL invalide %q : %v", line, err)
		}
		out = append(out, v)
	}
	return out
}

func isClose(a, b, rel, abs float64) bool {
	return math.Abs(a-b) <= math.Max(rel*math.Max(math.Abs(a), math.Abs(b)), abs)
}

type logLine struct {
	Event string `json:"event"`
	Line  int    `json:"line"`
	Code  string `json:"code"`
}

func TestFixtureCases(t *testing.T) {
	cf := loadCases(t)
	for _, c := range cf.Cases {
		t.Run(c.Name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := Run(Options{
				ModelPath: filepath.Join(fixtures, c.Model),
				InputPath: filepath.Join(fixtures, c.Input),
				OnError:   c.OnError,
			}, strings.NewReader(""), &stdout, &stderr)
			if code != c.ExitCode {
				t.Fatalf("code de sortie %d, attendu %d\nstderr:\n%s", code, c.ExitCode, stderr.String())
			}

			actual := parseJSONL[Prediction](t, stdout.Bytes())
			var expected []Prediction
			if c.Expected != nil {
				data, err := os.ReadFile(filepath.Join(fixtures, *c.Expected))
				if err != nil {
					t.Fatal(err)
				}
				expected = parseJSONL[Prediction](t, data)
			}
			if len(actual) != len(expected) {
				t.Fatalf("%d ligne(s) produite(s), %d attendue(s)", len(actual), len(expected))
			}
			for i := range expected {
				a, e := actual[i], expected[i]
				if a.ID != e.ID || a.ModelID != e.ModelID {
					t.Errorf("ligne %d : (%s, %s), attendu (%s, %s)", i+1, a.ID, a.ModelID, e.ID, e.ModelID)
				}
				for name, ev := range e.Prediction {
					av, ok := a.Prediction[name]
					if !ok || !isClose(av, ev, cf.Tolerance.Rel, cf.Tolerance.Abs) {
						t.Errorf("ligne %d : %s=%v, attendu %v", i+1, name, av, ev)
					}
				}
			}

			var got []rejection
			for _, ev := range parseJSONL[logLine](t, stderr.Bytes()) {
				if ev.Event == "input_rejected" {
					got = append(got, rejection{Line: ev.Line, Code: ev.Code})
				}
			}
			if len(got) != len(c.Rejected) {
				t.Fatalf("rejets %v, attendu %v", got, c.Rejected)
			}
			for i := range got {
				if got[i] != c.Rejected[i] {
					t.Errorf("rejet %d : %v, attendu %v", i, got[i], c.Rejected[i])
				}
			}
		})
	}
}

func TestScaledModelMatchesRawModel(t *testing.T) {
	raw, err := LoadModel(filepath.Join(fixtures, "model.json"))
	if err != nil {
		t.Fatal(err)
	}
	scaled, err := LoadModel(filepath.Join(fixtures, "model-scaled.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range [][]float64{{70, 3}, {45.5, 2}, {33.3, 1}, {0, 0}} {
		a, b := raw.Predict(v)["prix_eur"], scaled.Predict(v)["prix_eur"]
		if !isClose(a, b, 1e-12, 1e-6) {
			t.Errorf("%v : %v contre %v", v, a, b)
		}
	}
}

func TestInvalidModels(t *testing.T) {
	base, err := os.ReadFile(filepath.Join(fixtures, "model.json"))
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]string{
		"version":        strings.Replace(string(base), `"schema_version": 1`, `"schema_version": 2`, 1),
		"champ inconnu":  strings.Replace(string(base), `"kind"`, `"extra": 1, "kind"`, 1),
		"intercept":      strings.Replace(string(base), `"intercept": 20000,`, ``, 1),
		"nan":            strings.Replace(string(base), `20000`, `NaN`, 1),
		"poids":          strings.Replace(string(base), `[1800, 5000]`, `[1800]`, 1),
		"nom de feature": strings.Replace(string(base), `"surface_m2", "unit"`, `"surface m2", "unit"`, 1),
	}
	for name, doc := range cases {
		if _, err := ParseModel([]byte(doc)); err == nil {
			t.Errorf("%s : modèle accepté à tort", name)
		}
	}
}
