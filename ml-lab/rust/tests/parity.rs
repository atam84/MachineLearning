//! Parité : mêmes cas que Python et Go (`fixtures/linear/cases.json`).

use lab_predict::{LinearModel, Options, run};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
        .join("linear")
}

#[derive(Debug, Deserialize, PartialEq)]
struct Rejection {
    line: u64,
    code: String,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    model: String,
    input: String,
    on_error: String,
    exit_code: i32,
    expected: Option<String>,
    rejected: Vec<Rejection>,
}

#[derive(Debug, Deserialize)]
struct Tolerance {
    rel: f64,
    abs: f64,
}

#[derive(Debug, Deserialize)]
struct CaseFile {
    tolerance: Tolerance,
    cases: Vec<Case>,
}

fn parse_jsonl(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("JSONL invalide {l:?} : {e}")))
        .collect()
}

fn is_close(a: f64, b: f64, tol: &Tolerance) -> bool {
    (a - b).abs() <= (tol.rel * a.abs().max(b.abs())).max(tol.abs)
}

#[test]
fn fixture_cases() {
    let cf: CaseFile =
        serde_json::from_str(&fs::read_to_string(fixtures().join("cases.json")).unwrap()).unwrap();
    for case in &cf.cases {
        let opts = Options {
            model_path: fixtures().join(&case.model).to_string_lossy().into_owned(),
            input_path: fixtures().join(&case.input).to_string_lossy().into_owned(),
            skip_invalid: case.on_error == "skip",
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run(&opts, &mut Cursor::new(Vec::new()), &mut out, &mut err);
        let (out, err) = (
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        );
        assert_eq!(
            code, case.exit_code,
            "[{}] code de sortie\n{err}",
            case.name
        );

        let actual = parse_jsonl(&out);
        let expected = match &case.expected {
            Some(file) => parse_jsonl(&fs::read_to_string(fixtures().join(file)).unwrap()),
            None => Vec::new(),
        };
        assert_eq!(
            actual.len(),
            expected.len(),
            "[{}] nombre de lignes",
            case.name
        );
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a["id"], e["id"], "[{}] ligne {}", case.name, i + 1);
            assert_eq!(
                a["model_id"],
                e["model_id"],
                "[{}] ligne {}",
                case.name,
                i + 1
            );
            for (name, ev) in e["prediction"].as_object().unwrap() {
                let av = a["prediction"][name].as_f64().unwrap_or(f64::NAN);
                let ev = ev.as_f64().unwrap();
                assert!(
                    is_close(av, ev, &cf.tolerance),
                    "[{}] ligne {} : {name}={av}, attendu {ev}",
                    case.name,
                    i + 1
                );
            }
        }

        let rejected: Vec<Rejection> = parse_jsonl(&err)
            .into_iter()
            .filter(|ev| ev["event"] == "input_rejected")
            .map(|ev| serde_json::from_value(ev).unwrap())
            .collect();
        assert_eq!(rejected, case.rejected, "[{}] rejets", case.name);
    }
}

#[test]
fn scaled_model_matches_raw_model() {
    let raw = LinearModel::load(&fixtures().join("model.json")).unwrap();
    let scaled = LinearModel::load(&fixtures().join("model-scaled.json")).unwrap();
    let tol = Tolerance {
        rel: 1e-12,
        abs: 1e-6,
    };
    for v in [[70.0, 3.0], [45.5, 2.0], [33.3, 1.0], [0.0, 0.0]] {
        let (a, b) = (raw.predict(&v)["prix_eur"], scaled.predict(&v)["prix_eur"]);
        assert!(is_close(a, b, &tol), "{v:?} : {a} contre {b}");
    }
}

#[test]
fn invalid_models_are_rejected() {
    let base = fs::read_to_string(fixtures().join("model.json")).unwrap();
    let metadata_at = base.find("\"metadata\"").unwrap();
    let null_metadata = format!("{}\"metadata\": null\n}}", &base[..metadata_at]);
    let variants = [
        null_metadata,
        base.replace("\"schema_version\": 1", "\"schema_version\": 2"),
        base.replace("\"kind\"", "\"extra\": 1, \"kind\""),
        base.replace("\"intercept\": 20000,", ""),
        base.replace("20000", "NaN"),
        base.replace("[1800, 5000]", "[1800]"),
        base.replace("\"surface_m2\", \"unit\"", "\"surface m2\", \"unit\""),
    ];
    for doc in variants {
        assert!(
            LinearModel::from_json(&doc).is_err(),
            "modèle accepté à tort :\n{doc}"
        );
    }
}
