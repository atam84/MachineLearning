//! Contrat `linear-model.v1` : chargement, validation et prédiction JSONL.
//!
//! Les règles et leur ordre sont identiques à l'implémentation de référence Python
//! (`python/src/ml_lab/inference/linear.py`) et à Go (`go/internal/model`). Les fixtures de
//! `fixtures/linear` vérifient la parité.

use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: u32 = 1;

/// Codes de sortie communs aux CLI Python, Go et Rust (voir docs/GUIDE.md).
pub const EXIT_OK: i32 = 0;
pub const EXIT_FAILURE: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_MODEL: i32 = 3;
pub const EXIT_INPUT: i32 = 4;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    pub name: String,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preprocessing {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub mean: Option<Vec<f64>>,
    #[serde(default)]
    pub scale: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub name: String,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    pub intercept: f64,
    pub weights: Vec<f64>,
}

fn empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

/// Document `linear-model.v1` décodé et validé.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearModel {
    pub schema_version: u32,
    pub model_id: String,
    pub kind: String,
    pub features: Vec<Feature>,
    #[serde(default)]
    pub preprocessing: Option<Preprocessing>,
    pub outputs: Vec<Output>,
    #[serde(default = "empty_object")]
    pub metadata: Value,
}

/// Modèle absent, illisible ou non conforme (code de sortie 3).
#[derive(Debug)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

/// Ligne rejetée. `code` est partagé avec Python et Go.
#[derive(Debug, Clone, PartialEq)]
pub struct InputError {
    pub code: &'static str,
    pub message: String,
    pub record_id: Option<String>,
}

fn input_err(code: &'static str, message: impl Into<String>, id: Option<&str>) -> InputError {
    InputError {
        code,
        message: message.into(),
        record_id: id.map(str::to_owned),
    }
}

/// Une ligne de sortie conforme à `prediction.v1`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Prediction {
    pub id: String,
    pub model_id: String,
    pub prediction: BTreeMap<String, f64>,
}

fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl LinearModel {
    /// Lit et valide un fichier `linear-model.v1`.
    pub fn load(path: &Path) -> Result<Self, ModelError> {
        let text = std::fs::read_to_string(path).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => {
                ModelError(format!("fichier modèle introuvable : {}", path.display()))
            }
            _ => ModelError(format!("fichier modèle illisible : {e}")),
        })?;
        Self::from_json(text.trim_start_matches('\u{feff}'))
    }

    /// Décode et valide un document `linear-model.v1`.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let model: LinearModel = serde_json::from_str(text)
            .map_err(|e| ModelError(format!("JSON invalide ou champ inconnu : {e}")))?;
        model.validate()?;
        Ok(model)
    }

    fn validate(&self) -> Result<(), ModelError> {
        let err = |msg: String| Err(ModelError(msg));
        if self.schema_version != SCHEMA_VERSION {
            return err(format!("schema_version doit valoir {SCHEMA_VERSION}"));
        }
        if self.model_id.is_empty() {
            return err("model_id : texte non vide attendu".into());
        }
        if self.kind != "linear_regression" {
            return err("kind doit valoir 'linear_regression'".into());
        }
        if self.features.is_empty() {
            return err("features : tableau non vide attendu".into());
        }
        let mut names = HashSet::new();
        for (i, f) in self.features.iter().enumerate() {
            if !is_identifier(&f.name) {
                return err(format!(
                    "features[{i}].name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)"
                ));
            }
            if !names.insert(f.name.as_str()) {
                return err(format!("features[{i}].name : '{}' en double", f.name));
            }
        }
        let n = self.features.len();
        if let Some(p) = &self.preprocessing {
            match p.kind.as_str() {
                "none" => {
                    if p.mean.is_some() || p.scale.is_some() {
                        return err("preprocessing : mean/scale interdits avec type 'none'".into());
                    }
                }
                "standard_scaler" => {
                    let mean = p.mean.as_deref().unwrap_or_default();
                    let scale = p.scale.as_deref().unwrap_or_default();
                    if mean.len() != n {
                        return err(format!(
                            "preprocessing.mean : {} valeur(s) pour {n} feature(s)",
                            mean.len()
                        ));
                    }
                    if scale.len() != n {
                        return err(format!(
                            "preprocessing.scale : {} valeur(s) pour {n} feature(s)",
                            scale.len()
                        ));
                    }
                    if let Some(i) = scale.iter().position(|s| s.is_nan() || *s <= 0.0) {
                        return err(format!(
                            "preprocessing.scale[{i}] : valeur strictement positive attendue"
                        ));
                    }
                }
                _ => return err("preprocessing.type : 'none' ou 'standard_scaler' attendu".into()),
            }
        }
        if self.outputs.is_empty() {
            return err("outputs : tableau non vide attendu".into());
        }
        let mut seen = HashSet::new();
        for (i, o) in self.outputs.iter().enumerate() {
            if !is_identifier(&o.name) {
                return err(format!(
                    "outputs[{i}].name : identifiant attendu ([A-Za-z_][A-Za-z0-9_]*)"
                ));
            }
            if !seen.insert(o.name.as_str()) {
                return err(format!("outputs[{i}].name : '{}' en double", o.name));
            }
            if o.weights.len() != n {
                return err(format!(
                    "outputs[{i}].weights : {} valeur(s) pour {n} feature(s)",
                    o.weights.len()
                ));
            }
        }
        if !self.metadata.is_object() {
            return err("metadata : objet attendu".into());
        }
        Ok(())
    }

    /// Calcule les sorties pour des valeurs dans l'ordre des features.
    pub fn predict(&self, values: &[f64]) -> BTreeMap<String, f64> {
        let x: Vec<f64> = match &self.preprocessing {
            Some(Preprocessing {
                kind,
                mean: Some(mean),
                scale: Some(scale),
            }) if kind == "standard_scaler" => values
                .iter()
                .zip(mean)
                .zip(scale)
                .map(|((v, m), s)| (v - m) / s)
                .collect(),
            _ => values.to_vec(),
        };
        self.outputs
            .iter()
            .map(|o| {
                // Somme séquentielle, même ordre qu'en Python et Go (Rust ne fusionne pas en FMA).
                let mut acc = o.intercept;
                for (w, xi) in o.weights.iter().zip(&x) {
                    acc += w * xi;
                }
                (o.name.clone(), acc)
            })
            .collect()
    }

    /// Valide une ligne JSONL (déjà débarrassée des espaces) et calcule la prédiction.
    pub fn predict_line(&self, line: &str) -> Result<Prediction, InputError> {
        // serde_json refuse NaN/Infinity, les données en trop et les nombres hors limites (1e400).
        let value: Value = serde_json::from_str(line)
            .map_err(|e| input_err("invalid_json", format!("JSON invalide : {e}"), None))?;
        let obj = value
            .as_object()
            .ok_or_else(|| input_err("invalid_record", "la ligne doit être un objet JSON", None))?;
        let id = match obj.get("id").and_then(Value::as_str) {
            Some(s) if !s.is_empty() => s,
            _ => {
                return Err(input_err(
                    "missing_id",
                    "champ 'id' absent, vide ou non textuel",
                    None,
                ));
            }
        };
        let features = obj
            .get("features")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                input_err(
                    "missing_features",
                    "champ 'features' absent ou non objet",
                    Some(id),
                )
            })?;
        let mut values = Vec::with_capacity(self.features.len());
        for f in &self.features {
            let v = features.get(&f.name).ok_or_else(|| {
                input_err(
                    "missing_feature",
                    format!("feature '{}' absente", f.name),
                    Some(id),
                )
            })?;
            let num = v.as_f64().ok_or_else(|| {
                input_err(
                    "invalid_value",
                    format!("feature '{}' : nombre attendu", f.name),
                    Some(id),
                )
            })?;
            values.push(num);
        }
        // serde_json::Map est trié : la première clé inconnue est la première par ordre alphabétique.
        if let Some(unknown) = features
            .keys()
            .find(|k| !self.features.iter().any(|f| &f.name == *k))
        {
            return Err(input_err(
                "unknown_feature",
                format!("feature inconnue '{unknown}'"),
                Some(id),
            ));
        }
        let prediction = self.predict(&values);
        for o in &self.outputs {
            let v = prediction[&o.name];
            if !v.is_finite() {
                return Err(input_err(
                    "non_finite_prediction",
                    format!("sortie '{}' non finie ({v})", o.name),
                    Some(id),
                ));
            }
        }
        Ok(Prediction {
            id: id.to_owned(),
            model_id: self.model_id.clone(),
            prediction,
        })
    }
}

// ------------------------------------------------------------------ journal et exécution

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    // Algorithme de H. Hinnant : jours depuis 1970-01-01 -> date grégorienne.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// Horodatage UTC à la seconde, ex. `2026-12-06T16:10:05Z`.
pub fn utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let rem = secs.rem_euclid(86_400);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Écrit un événement JSONL : ts, level, step, event, puis les champs dans l'ordre donné.
pub fn log_event(w: &mut dyn Write, level: &str, event: &str, fields: &[(&str, Value)]) {
    let mut line = format!(
        "{{\"ts\":{},\"level\":{},\"step\":\"predict\",\"event\":{}",
        Value::from(utc_now()),
        Value::from(level),
        Value::from(event)
    );
    for (key, value) in fields {
        line.push_str(&format!(",{}:{}", Value::from(*key), value));
    }
    line.push_str("}\n");
    let _ = w.write_all(line.as_bytes());
    let _ = w.flush();
}

/// Options de la commande predict.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub model_path: String,
    /// `-` pour stdin.
    pub input_path: String,
    /// `false` : tout ou rien (`fail`) ; `true` : ignorer les lignes invalides (`skip`).
    pub skip_invalid: bool,
}

/// Exécute predict : prédictions JSONL sur `stdout`, journal JSONL sur `stderr`.
pub fn run(
    opts: &Options,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> i32 {
    let started = Instant::now();
    let elapsed = || Value::from(started.elapsed().as_millis() as u64);

    let model = match LinearModel::load(Path::new(&opts.model_path)) {
        Ok(m) => m,
        Err(e) => {
            log_event(
                stderr,
                "ERROR",
                "model_invalid",
                &[
                    ("model", Value::from(opts.model_path.as_str())),
                    ("message", Value::from(e.0)),
                ],
            );
            return EXIT_MODEL;
        }
    };

    let mut file_reader;
    let reader: &mut dyn BufRead = if opts.input_path == "-" {
        stdin
    } else {
        match File::open(&opts.input_path) {
            Ok(f) => {
                file_reader = BufReader::new(f);
                &mut file_reader
            }
            Err(e) => {
                log_event(
                    stderr,
                    "ERROR",
                    "input_unreadable",
                    &[
                        ("input", Value::from(opts.input_path.as_str())),
                        ("message", Value::from(e.to_string())),
                    ],
                );
                return EXIT_INPUT;
            }
        }
    };

    let (mut accepted, mut rejected, mut line_no) = (0u64, 0u64, 0u64);
    let mut buffered: Vec<String> = Vec::new();
    let mut raw = Vec::new();
    loop {
        raw.clear();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                log_event(
                    stderr,
                    "ERROR",
                    "input_unreadable",
                    &[
                        ("input", Value::from(opts.input_path.as_str())),
                        ("message", Value::from(e.to_string())),
                    ],
                );
                return EXIT_INPUT;
            }
        }
        line_no += 1;
        let bytes = if line_no == 1 {
            raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&raw)
        } else {
            &raw[..]
        };
        let result = match std::str::from_utf8(bytes) {
            Ok(text) if text.trim().is_empty() => continue,
            Ok(text) => model.predict_line(text.trim()),
            Err(_) => Err(input_err(
                "invalid_json",
                "ligne non encodée en UTF-8",
                None,
            )),
        };
        match result {
            Ok(pred) => {
                accepted += 1;
                let line =
                    serde_json::to_string(&pred).expect("sérialisation d'une prédiction finie");
                if opts.skip_invalid {
                    let _ = writeln!(stdout, "{line}");
                } else {
                    buffered.push(line);
                }
            }
            Err(e) => {
                rejected += 1;
                let level = if opts.skip_invalid { "WARN" } else { "ERROR" };
                log_event(
                    stderr,
                    level,
                    "input_rejected",
                    &[
                        ("line", Value::from(line_no)),
                        ("id", e.record_id.clone().map_or(Value::Null, Value::from)),
                        ("code", Value::from(e.code)),
                        ("message", Value::from(e.message.clone())),
                    ],
                );
                if !opts.skip_invalid {
                    log_event(
                        stderr,
                        "ERROR",
                        "predict_failed",
                        &[
                            ("model_id", Value::from(model.model_id.as_str())),
                            ("accepted", Value::from(accepted)),
                            ("rejected", Value::from(rejected)),
                            ("duration_ms", elapsed()),
                        ],
                    );
                    return EXIT_INPUT;
                }
            }
        }
    }
    for line in &buffered {
        let _ = writeln!(stdout, "{line}");
    }
    if let Err(e) = stdout.flush() {
        log_event(
            stderr,
            "ERROR",
            "output_failed",
            &[("message", Value::from(e.to_string()))],
        );
        return EXIT_FAILURE;
    }
    log_event(
        stderr,
        "INFO",
        "predict_complete",
        &[
            ("model_id", Value::from(model.model_id.as_str())),
            ("accepted", Value::from(accepted)),
            ("rejected", Value::from(rejected)),
            ("duration_ms", elapsed()),
        ],
    );
    EXIT_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_428), (2025, 12, 6));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[test]
    fn identifiers() {
        assert!(is_identifier("surface_m2"));
        assert!(is_identifier("_x"));
        assert!(!is_identifier("2x"));
        assert!(!is_identifier("surface m2"));
        assert!(!is_identifier(""));
    }

    #[test]
    fn overflow_is_invalid_json() {
        assert!(serde_json::from_str::<Value>("1e400").is_err());
        assert!(serde_json::from_str::<Value>("NaN").is_err());
    }
}
