//! Commande `lab-predict` : prédiction JSONL avec un modèle `linear-model.v1`.
//!
//! ```text
//! cargo run -- --model ../fixtures/linear/model.json --input ../fixtures/linear/input.jsonl
//! ```

use lab_predict::{EXIT_OK, EXIT_USAGE, Options, run};
use std::io::{self, BufWriter};
use std::process::exit;

const USAGE: &str =
    "Usage : lab-predict --model <modele.json> [--input <entrees.jsonl>|-] [--on-error fail|skip]

  --model     fichier linear-model.v1 (JSON), obligatoire
  --input     fichier JSONL, ou - pour stdin (défaut)
  --on-error  fail : tout ou rien (code 4) ; skip : ignorer les lignes invalides (défaut : fail)
  --version   afficher la version
  -h, --help  afficher cette aide";

enum Command {
    Run(Options),
    Help,
    Version,
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    let mut model = None;
    let mut input = String::from("-");
    let mut on_error = String::from("fail");
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let (key, inline) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_owned())),
            _ => (arg.as_str(), None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            inline
                .clone()
                .or_else(|| it.next().cloned())
                .ok_or(format!("valeur manquante pour {name}"))
        };
        match key {
            "-h" | "--help" => return Ok(Command::Help),
            "--version" => return Ok(Command::Version),
            "--model" | "-model" => model = Some(value("--model")?),
            "--input" | "-input" => input = value("--input")?,
            "--on-error" | "-on-error" => on_error = value("--on-error")?,
            other => return Err(format!("argument inconnu : {other}")),
        }
    }
    let model_path = model.ok_or("--model est obligatoire")?;
    let skip_invalid = match on_error.as_str() {
        "fail" => false,
        "skip" => true,
        other => {
            return Err(format!(
                "--on-error : 'fail' ou 'skip' attendu, reçu '{other}'"
            ));
        }
    };
    Ok(Command::Run(Options {
        model_path,
        input_path: input,
        skip_invalid,
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(Command::Help) => {
            println!("{USAGE}");
            exit(EXIT_OK);
        }
        Ok(Command::Version) => println!("lab-predict (Rust) {}", env!("CARGO_PKG_VERSION")),
        Ok(Command::Run(opts)) => {
            let stdin = io::stdin();
            let mut stdin = stdin.lock();
            let mut stdout = BufWriter::new(io::stdout().lock());
            let mut stderr = io::stderr().lock();
            let code = run(&opts, &mut stdin, &mut stdout, &mut stderr);
            drop(stdout);
            exit(code);
        }
        Err(msg) => {
            eprintln!("lab-predict : {msg}\n\n{USAGE}");
            exit(EXIT_USAGE);
        }
    }
}
