//! Three workloads of three prompts each: free chat, the edit test of
//! `kinetic bench` and two like it, and a coding agent's session replayed
//! up to the turn where it rewrites a file it read. Chat prompts use the
//! ChatML format with reasoning off.

pub struct Workload {
    pub name: &'static str,
    pub prompts: Vec<String>,
}

pub fn all() -> Vec<Workload> {
    vec![
        Workload {
            name: "chat",
            prompts: CHAT.iter().map(|q| chat(&[("user", q)])).collect(),
        },
        Workload {
            name: "edit",
            prompts: EDITS.iter().map(|e| edit(e)).collect(),
        },
        Workload {
            name: "agent",
            prompts: vec![
                agent(&TEXTSTATS_SESSION),
                agent(&CONFIG_SESSION),
                agent(&ROUTES_SESSION),
            ],
        },
    ]
}

const CHAT: [&str; 3] = [
    "Explain how a hash map handles collisions, and when open addressing beats chaining.",
    "Write a short story, about two hundred words, about a lighthouse keeper who finds a message in a bottle.",
    "What are the trade-offs between TCP and UDP for a multiplayer game? Give concrete examples.",
];

fn chat(turns: &[(&str, &str)]) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    for (role, text) in turns {
        out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

/// The file of the edit test of `kinetic bench`.
const EDIT_FILE: &str = "pub fn summarize(values: &[i64]) -> (i64, i64, f64) {
    let mut count = 0;
    let mut sum = 0;
    for v in values {
        if *v >= 0 {
            count += 1;
            sum += v;
        }
    }
    let mean = if count == 0 { 0.0 } else { sum as f64 / count as f64 };
    (count, sum, mean)
}

pub fn histogram(values: &[i64], width: i64) -> Vec<(i64, usize)> {
    let mut buckets: Vec<(i64, usize)> = Vec::new();
    for v in values {
        let key = v / width;
        match buckets.iter_mut().find(|(k, _)| *k == key) {
            Some((_, n)) => *n += 1,
            None => buckets.push((key, 1)),
        }
    }
    buckets.sort();
    buckets
}
";

const EDITS: [&str; 3] = [
    "`count` renamed to `total`",
    "`values` renamed to `samples`",
    "`histogram` renamed to `bucketize`",
];

/// The edit test's prompt for `edit`: a file, and the start of its copy.
fn edit(edit: &str) -> String {
    format!("Here is a file:\n```rust\n{EDIT_FILE}```\n\nThe same file with {edit}:\n```rust\n")
}

/// A recorded agent session: the task, then the tool calls the agent made.
struct Session {
    task: &'static str,
    calls: &'static [Call],
}

/// A tool's name, the arguments it was called with and what it returned.
type Call = (
    &'static str,
    &'static [(&'static str, &'static str)],
    Output,
);

/// What a tool returned: a file read with line numbers, or plain text.
#[derive(Clone, Copy)]
enum Output {
    File(&'static str),
    Text(&'static str),
}

const SYSTEM: &str = "You are a coding agent working in the user's repository from a terminal. \
Use the tools to read files before changing them, make the smallest change that does the task, \
and keep the existing style of the code. Prefer editing a file over rewriting it; when you \
rewrite a file, write all of it. Run the tests after a change and fix what fails. Answer in a \
few sentences once the task is done.";

const TOOLS: &[&str] = &[
    r#"{"type":"function","function":{"name":"read","description":"Reads a file and returns its lines, numbered from 1.","parameters":{"type":"object","properties":{"filePath":{"type":"string","description":"Path of the file"},"offset":{"type":"integer","description":"First line to read"},"limit":{"type":"integer","description":"Most lines to read"}},"required":["filePath"]}}}"#,
    r#"{"type":"function","function":{"name":"edit","description":"Replaces oldString with newString in a file. oldString must occur exactly once and match the file exactly, indentation included.","parameters":{"type":"object","properties":{"filePath":{"type":"string"},"oldString":{"type":"string"},"newString":{"type":"string"}},"required":["filePath","oldString","newString"]}}}"#,
    r#"{"type":"function","function":{"name":"write","description":"Writes a whole file, replacing what it held.","parameters":{"type":"object","properties":{"filePath":{"type":"string"},"content":{"type":"string"}},"required":["filePath","content"]}}}"#,
    r#"{"type":"function","function":{"name":"bash","description":"Runs a shell command in the repository and returns its output.","parameters":{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string","description":"What the command does, in a few words"}},"required":["command","description"]}}}"#,
    r#"{"type":"function","function":{"name":"grep","description":"Searches file contents for a regular expression and returns matching lines with their paths and numbers.","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"include":{"type":"string","description":"Glob of files to search"}},"required":["pattern"]}}}"#,
];

fn agent(session: &Session) -> String {
    let mut out = format!(
        "<|im_start|>system\nReasoning effort is set to off.\n\n{SYSTEM}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    );
    for tool in TOOLS {
        out.push_str(tool);
        out.push('\n');
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n");
    out.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", session.task));
    for (name, args, output) in session.calls {
        out.push_str(&format!(
            "<|im_start|>assistant\n<think></think><tool_call>\n<function={name}>\n"
        ));
        for (key, value) in *args {
            out.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        out.push_str("</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n");
        match output {
            Output::File(text) => out.push_str(&numbered(text)),
            Output::Text(text) => out.push_str(text),
        }
        out.push_str("\n<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

/// `text` as the read tool shows it.
fn numbered(text: &str) -> String {
    let lines: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(i, line)| format!("{:05}| {line}", i + 1))
        .collect();
    format!("<file>\n{}\n</file>", lines.join("\n"))
}

const TEXTSTATS: &str = r#""""Small text statistics used by the report tool."""
import re
from collections import Counter

WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    """Lower-cased words of `text`, punctuation dropped."""
    return WORD.findall(text.lower())


def sentence_count(text: str) -> int:
    """Number of sentences: runs of text ending in '.', '!' or '?'."""
    parts = re.split(r"[.!?]+", text)
    return sum(1 for p in parts if p.strip())


def average_word_length(text: str) -> float:
    """Mean length of the words of `text`, 0.0 when it has none."""
    ws = words(text)
    if not ws:
        return 0.0
    return sum(len(w) for w in ws) / len(ws)


def word_frequencies(text: str, top: int = 5) -> list[tuple[str, int]]:
    """Return the `top` most common words in `text` with their counts.

    Words are compared case-insensitively and stripped of punctuation.
    Ties are broken alphabetically.
    """
    raise NotImplementedError


def longest_words(text: str, n: int = 3) -> list[str]:
    """The `n` longest distinct words, longest first, ties alphabetical."""
    unique = sorted(set(words(text)))
    unique.sort(key=len, reverse=True)
    return unique[:n]


def summary(text: str) -> dict[str, object]:
    """Everything the report tool prints for one document."""
    return {
        "words": len(words(text)),
        "sentences": sentence_count(text),
        "average_word_length": round(average_word_length(text), 2),
        "top_words": word_frequencies(text),
        "longest_words": longest_words(text),
    }
"#;

const TEXTSTATS_TESTS: &str = r#"import unittest

from textstats import longest_words, sentence_count, summary, word_frequencies


class WordFrequencies(unittest.TestCase):
    def test_counts_and_orders(self):
        text = "The cat and the hat. The cat sat!"
        self.assertEqual(word_frequencies(text, 3), [("the", 3), ("cat", 2), ("and", 1)])

    def test_ties_are_alphabetical(self):
        self.assertEqual(word_frequencies("b a c b a c", 2), [("a", 2), ("b", 2)])

    def test_empty_text(self):
        self.assertEqual(word_frequencies("   ", 5), [])


class Sentences(unittest.TestCase):
    def test_counts_sentences(self):
        self.assertEqual(sentence_count("One. Two! Three?"), 3)


class Longest(unittest.TestCase):
    def test_longest_first(self):
        self.assertEqual(longest_words("a bb ccc dd", 2), ["ccc", "bb"])


class Summary(unittest.TestCase):
    def test_summary_keys(self):
        keys = set(summary("Hello world.").keys())
        self.assertEqual(keys, {"words", "sentences", "average_word_length", "top_words", "longest_words"})


if __name__ == "__main__":
    unittest.main()
"#;

const TEXTSTATS_FAILURES: &str = r#"EEE..E
======================================================================
ERROR: test_counts_and_orders (test_textstats.WordFrequencies.test_counts_and_orders)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "test_textstats.py", line 9, in test_counts_and_orders
    self.assertEqual(word_frequencies(text, 3), [("the", 3), ("cat", 2), ("and", 1)])
                     ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "textstats.py", line 34, in word_frequencies
    raise NotImplementedError
NotImplementedError

======================================================================
ERROR: test_empty_text (test_textstats.WordFrequencies.test_empty_text)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "test_textstats.py", line 15, in test_empty_text
    self.assertEqual(word_frequencies("   ", 5), [])
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "textstats.py", line 34, in word_frequencies
    raise NotImplementedError
NotImplementedError

----------------------------------------------------------------------
Ran 6 tests in 0.001s

FAILED (errors=4)"#;

const TEXTSTATS_SESSION: Session = Session {
    task: "Implement word_frequencies in textstats.py so that every test in test_textstats.py passes. Run the tests with: python -m unittest -q",
    calls: &[
        ("read", &[("filePath", "textstats.py")], Output::File(TEXTSTATS)),
        (
            "read",
            &[("filePath", "test_textstats.py")],
            Output::File(TEXTSTATS_TESTS),
        ),
        (
            "bash",
            &[
                ("command", "python -m unittest -q"),
                ("description", "Run the tests"),
            ],
            Output::Text(TEXTSTATS_FAILURES),
        ),
    ],
};

const CONFIG: &str = r##"use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// Settings of the sync daemon, read from a `key = value` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub listen: String,
    pub workers: usize,
    pub retries: u32,
    pub verbose: bool,
    pub peers: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            listen: "127.0.0.1:7070".into(),
            workers: 4,
            retries: 3,
            verbose: false,
            peers: Vec::new(),
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum ConfigError {
    Io(String),
    Syntax { line: usize, text: String },
    Value { key: String, value: String },
    Unknown(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io(e) => write!(f, "cannot read the config: {e}"),
            ConfigError::Syntax { line, text } => write!(f, "line {line}: expected key = value, got {text:?}"),
            ConfigError::Value { key, value } => write!(f, "bad value {value:?} for {key}"),
            ConfigError::Unknown(key) => write!(f, "unknown key {key}"),
        }
    }
}

pub fn load(path: &Path) -> Result<Config, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(e.to_string()))?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<Config, ConfigError> {
    let mut values = HashMap::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(ConfigError::Syntax { line: i + 1, text: raw.to_string() });
        };
        values.insert(key.trim().to_string(), value.trim().to_string());
    }
    let mut config = Config::default();
    for (key, value) in values {
        let bad = || ConfigError::Value { key: key.clone(), value: value.clone() };
        match key.as_str() {
            "listen" => config.listen = value.clone(),
            "workers" => config.workers = value.parse().map_err(|_| bad())?,
            "retries" => config.retries = value.parse().map_err(|_| bad())?,
            "verbose" => config.verbose = value.parse().map_err(|_| bad())?,
            "peers" => config.peers = value.split(',').map(|p| p.trim().to_string()).collect(),
            _ => return Err(ConfigError::Unknown(key)),
        }
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_fill_missing_keys() {
        let config = parse("workers = 8\n").unwrap();
        assert_eq!(config.workers, 8);
        assert_eq!(config.retries, 3);
    }

    #[test]
    fn comments_and_blank_lines_are_skipped() {
        let config = parse("# peers\n\npeers = a:1, b:2 # two\n").unwrap();
        assert_eq!(config.peers, ["a:1", "b:2"]);
    }

    #[test]
    fn unknown_keys_are_errors() {
        assert_eq!(parse("color = red").unwrap_err(), ConfigError::Unknown("color".into()));
    }
}
"##;

const CONFIG_GREP: &str = r#"src/daemon.rs:41:        let config = config::load(&args.config)?;
src/daemon.rs:58:        for _ in 0..config.retries {
src/daemon.rs:63:            let stream = TcpStream::connect(peer)?;
src/daemon.rs:64:            stream.set_read_timeout(None)?;
src/main.rs:12:    let config = config::load(Path::new("sync.conf"))?;"#;

const CONFIG_SESSION: Session = Session {
    task: "Add a `timeout_ms` setting to the config in src/config.rs: a u64, default 5000, parsed like the others, with a test that it is read. Then use it in src/daemon.rs instead of the read timeout of None.",
    calls: &[
        (
            "grep",
            &[("pattern", "config|timeout"), ("include", "src/*.rs")],
            Output::Text(CONFIG_GREP),
        ),
        (
            "read",
            &[("filePath", "src/config.rs")],
            Output::File(CONFIG),
        ),
    ],
};

const ROUTES: &str = r#"import { Router } from "express";
import { db } from "./db.js";
import { requireUser } from "./auth.js";

const router = Router();

function toNote(row) {
  return {
    id: row.id,
    title: row.title,
    body: row.body,
    tags: row.tags ? row.tags.split(",") : [],
    updatedAt: new Date(row.updated_at).toISOString(),
  };
}

function validateNote(input) {
  const errors = [];
  if (typeof input.title !== "string" || input.title.trim() === "") {
    errors.push("title is required");
  }
  if (input.body !== undefined && typeof input.body !== "string") {
    errors.push("body must be a string");
  }
  if (input.tags !== undefined && !Array.isArray(input.tags)) {
    errors.push("tags must be a list");
  }
  return errors;
}

router.get("/notes", requireUser, async (req, res) => {
  const rows = await db.all(
    "SELECT * FROM notes WHERE owner = ? ORDER BY updated_at DESC",
    req.user.id,
  );
  res.json(rows.map(toNote));
});

router.get("/notes/:id", requireUser, async (req, res) => {
  const row = await db.get("SELECT * FROM notes WHERE id = ? AND owner = ?", req.params.id, req.user.id);
  if (!row) {
    return res.status(404).json({ error: "not found" });
  }
  res.json(toNote(row));
});

router.post("/notes", requireUser, async (req, res) => {
  const errors = validateNote(req.body);
  if (errors.length > 0) {
    return res.status(400).json({ errors });
  }
  const { title, body = "", tags = [] } = req.body;
  const result = await db.run(
    "INSERT INTO notes (owner, title, body, tags, updated_at) VALUES (?, ?, ?, ?, ?)",
    req.user.id,
    title.trim(),
    body,
    tags.join(","),
    Date.now(),
  );
  const row = await db.get("SELECT * FROM notes WHERE id = ?", result.lastID);
  res.status(201).json(toNote(row));
});

router.delete("/notes/:id", requireUser, async (req, res) => {
  const result = await db.run("DELETE FROM notes WHERE id = ? AND owner = ?", req.params.id, req.user.id);
  if (result.changes === 0) {
    return res.status(404).json({ error: "not found" });
  }
  res.status(204).end();
});

export default router;
"#;

const ROUTES_SESSION: Session = Session {
    task: "Add a PUT /notes/:id route to src/routes/notes.js that updates the title, body and tags of a note the user owns, validated like POST, answering 404 when there is no such note. Write the whole file back.",
    calls: &[
        (
            "read",
            &[("filePath", "src/routes/notes.js")],
            Output::File(ROUTES),
        ),
        (
            "bash",
            &[
                ("command", "npm test -- --silent"),
                ("description", "Run the test suite before the change"),
            ],
            Output::Text("PASS test/notes.test.js\n  notes\n    ✓ lists notes newest first (21 ms)\n    ✓ creates a note (9 ms)\n    ✓ rejects a note without title (3 ms)\n    ✓ deletes a note (6 ms)\n\nTest Suites: 1 passed, 1 total\nTests:       4 passed, 4 total"),
        ),
    ],
};
