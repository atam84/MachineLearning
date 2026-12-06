// Package model implémente le contrat linear-model.v1 : chargement, validation et prédiction.
//
// Les règles et leur ordre sont identiques à l'implémentation de référence Python
// (python/src/ml_lab/inference/linear.py) et à Rust (rust/src/lib.rs). Les fixtures de
// fixtures/linear vérifient la parité.
package model

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"sort"
	"unicode/utf8"
)

// SchemaVersion est la seule version du contrat acceptée par ce chargeur.
const SchemaVersion = 1

var nameRE = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// Feature décrit une entrée du modèle.
type Feature struct {
	Name        string `json:"name"`
	Unit        string `json:"unit,omitempty"`
	Description string `json:"description,omitempty"`
}

// Preprocessing décrit la transformation appliquée aux features brutes.
type Preprocessing struct {
	Type  string    `json:"type"`
	Mean  []float64 `json:"mean,omitempty"`
	Scale []float64 `json:"scale,omitempty"`
}

// Output porte les coefficients d'une sortie. Intercept est un pointeur pour détecter son absence.
type Output struct {
	Name        string    `json:"name"`
	Unit        string    `json:"unit,omitempty"`
	Description string    `json:"description,omitempty"`
	Intercept   *float64  `json:"intercept"`
	Weights     []float64 `json:"weights"`
}

// LinearModel est le document linear-model.v1 décodé.
type LinearModel struct {
	SchemaVersion int             `json:"schema_version"`
	ModelID       string          `json:"model_id"`
	Kind          string          `json:"kind"`
	Features      []Feature       `json:"features"`
	Preprocessing *Preprocessing  `json:"preprocessing,omitempty"`
	Outputs       []Output        `json:"outputs"`
	Metadata      json.RawMessage `json:"metadata,omitempty"`

	featureIndex map[string]struct{}
}

// ModelError signale un modèle absent, illisible ou non conforme (code de sortie 3).
type ModelError struct{ Msg string }

func (e *ModelError) Error() string { return e.Msg }

func modelErrorf(format string, args ...any) error {
	return &ModelError{Msg: fmt.Sprintf(format, args...)}
}

// InputError signale une ligne rejetée. Code est partagé avec Python et Rust.
type InputError struct {
	Code     string
	Message  string
	RecordID *string
}

func (e *InputError) Error() string { return e.Code + ": " + e.Message }

// LoadModel lit et valide un fichier linear-model.v1.
func LoadModel(path string) (*LinearModel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, modelErrorf("fichier modèle introuvable : %s", path)
		}
		return nil, modelErrorf("fichier modèle illisible : %v", err)
	}
	return ParseModel(bytes.TrimPrefix(data, []byte("\xef\xbb\xbf")))
}

// ParseModel décode et valide un document linear-model.v1.
func ParseModel(data []byte) (*LinearModel, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var m LinearModel
	if err := dec.Decode(&m); err != nil {
		return nil, modelErrorf("JSON invalide ou champ inconnu : %v", err)
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, modelErrorf("JSON invalide : données après l'objet")
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

func (m *LinearModel) validate() error {
	if m.SchemaVersion != SchemaVersion {
		return modelErrorf("schema_version doit valoir %d", SchemaVersion)
	}
	if m.ModelID == "" {
		return modelErrorf("model_id : texte non vide attendu")
	}
	if m.Kind != "linear_regression" {
		return modelErrorf("kind doit valoir 'linear_regression'")
	}
	if len(m.Features) == 0 {
		return modelErrorf("features : tableau non vide attendu")
	}
	m.featureIndex = make(map[string]struct{}, len(m.Features))
	for i, f := range m.Features {
		if !nameRE.MatchString(f.Name) {
			return modelErrorf("features[%d].name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)", i)
		}
		if _, dup := m.featureIndex[f.Name]; dup {
			return modelErrorf("features[%d].name : '%s' en double", i, f.Name)
		}
		m.featureIndex[f.Name] = struct{}{}
	}
	n := len(m.Features)
	if p := m.Preprocessing; p != nil {
		switch p.Type {
		case "none":
			if p.Mean != nil || p.Scale != nil {
				return modelErrorf("preprocessing : mean/scale interdits avec type 'none'")
			}
		case "standard_scaler":
			if len(p.Mean) != n {
				return modelErrorf("preprocessing.mean : %d valeur(s) pour %d feature(s)", len(p.Mean), n)
			}
			if len(p.Scale) != n {
				return modelErrorf("preprocessing.scale : %d valeur(s) pour %d feature(s)", len(p.Scale), n)
			}
			for i, s := range p.Scale {
				if !(s > 0) {
					return modelErrorf("preprocessing.scale[%d] : valeur strictement positive attendue", i)
				}
			}
		default:
			return modelErrorf("preprocessing.type : 'none' ou 'standard_scaler' attendu")
		}
	}
	if len(m.Outputs) == 0 {
		return modelErrorf("outputs : tableau non vide attendu")
	}
	seen := make(map[string]struct{}, len(m.Outputs))
	for i, o := range m.Outputs {
		if !nameRE.MatchString(o.Name) {
			return modelErrorf("outputs[%d].name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)", i)
		}
		if _, dup := seen[o.Name]; dup {
			return modelErrorf("outputs[%d].name : '%s' en double", i, o.Name)
		}
		seen[o.Name] = struct{}{}
		if o.Intercept == nil {
			return modelErrorf("outputs[%d].intercept : champ requis", i)
		}
		if len(o.Weights) != n {
			return modelErrorf("outputs[%d].weights : %d valeur(s) pour %d feature(s)", i, len(o.Weights), n)
		}
	}
	if len(m.Metadata) > 0 && m.Metadata[0] != '{' {
		return modelErrorf("metadata : objet attendu")
	}
	return nil
}

// Predict calcule les sorties pour des valeurs dans l'ordre des features.
func (m *LinearModel) Predict(values []float64) map[string]float64 {
	x := values
	if p := m.Preprocessing; p != nil && p.Type == "standard_scaler" {
		x = make([]float64, len(values))
		for i, v := range values {
			x[i] = (v - p.Mean[i]) / p.Scale[i]
		}
	}
	out := make(map[string]float64, len(m.Outputs))
	for _, o := range m.Outputs {
		acc := *o.Intercept
		for i, w := range o.Weights {
			// La conversion explicite impose un arrondi après la multiplication : sans elle,
			// le compilateur peut fusionner w*x+acc en FMA (arm64, ppc64…) et s'écarter de Python.
			acc += float64(w * x[i])
		}
		out[o.Name] = acc
	}
	return out
}

// Prediction est une ligne de sortie conforme à prediction.v1.
type Prediction struct {
	ID         string             `json:"id"`
	ModelID    string             `json:"model_id"`
	Prediction map[string]float64 `json:"prediction"`
}

func inputErr(code, msg string, id *string) *InputError {
	return &InputError{Code: code, Message: msg, RecordID: id}
}

// PredictLine valide une ligne JSONL (déjà débarrassée des espaces) et calcule la prédiction.
func (m *LinearModel) PredictLine(line []byte) (*Prediction, *InputError) {
	if !utf8.Valid(line) {
		return nil, inputErr("invalid_json", "ligne non encodée en UTF-8", nil)
	}
	var raw any
	// Unmarshal refuse NaN/Infinity, les données en trop et les nombres hors limites (1e400).
	if err := json.Unmarshal(line, &raw); err != nil {
		return nil, inputErr("invalid_json", "JSON invalide : "+err.Error(), nil)
	}
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, inputErr("invalid_record", "la ligne doit être un objet JSON", nil)
	}
	id, ok := obj["id"].(string)
	if !ok || id == "" {
		return nil, inputErr("missing_id", "champ 'id' absent, vide ou non textuel", nil)
	}
	features, ok := obj["features"].(map[string]any)
	if !ok {
		return nil, inputErr("missing_features", "champ 'features' absent ou non objet", &id)
	}
	values := make([]float64, len(m.Features))
	for i, f := range m.Features {
		v, present := features[f.Name]
		if !present {
			return nil, inputErr("missing_feature", fmt.Sprintf("feature '%s' absente", f.Name), &id)
		}
		num, isNum := v.(float64)
		if !isNum {
			return nil, inputErr("invalid_value", fmt.Sprintf("feature '%s' : nombre attendu", f.Name), &id)
		}
		values[i] = num
	}
	var unknown []string
	for k := range features {
		if _, known := m.featureIndex[k]; !known {
			unknown = append(unknown, k)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return nil, inputErr("unknown_feature", fmt.Sprintf("feature inconnue '%s'", unknown[0]), &id)
	}
	pred := m.Predict(values)
	for _, o := range m.Outputs {
		if v := pred[o.Name]; math.IsInf(v, 0) || math.IsNaN(v) {
			return nil, inputErr("non_finite_prediction", fmt.Sprintf("sortie '%s' non finie (%v)", o.Name, v), &id)
		}
	}
	return &Prediction{ID: id, ModelID: m.ModelID, Prediction: pred}, nil
}
