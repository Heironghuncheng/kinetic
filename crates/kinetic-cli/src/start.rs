//! `kinetic` alone in a terminal: the home screen, and what its tiles open.

use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::tui::home::{self, Tile};
use crate::tui::{self, models, Action, Here, Model, Term};
use crate::{browser, console, Result};

pub fn run() -> Result<()> {
    println!("Welcome to Kinetic. Checking this computer...");
    let here = Here::check();
    let settings = crate::config::Settings::load();
    let badge = crate::update::available(&settings, false)
        .map(|v| format!("Kinetic {v} is out   u updates"));
    let mut term = Term::enter()?;
    let mut focus = 0;
    loop {
        match step(&mut term, &here, &mut focus, badge.as_deref()) {
            Err(e) if tui::is_quit(&e) => return Ok(()),
            Err(e) => return Err(e.into()),
            Ok(None) => {}
            Ok(Some((action, model, device))) => {
                term.suspend(|| launch(action, &model, device))?;
            }
        }
    }
}

type Todo = Option<(Action, Model, &'static str)>;

/// The home screen and the screens a tile opens, up to something to run.
fn step(term: &mut Term, here: &Here, focus: &mut usize, badge: Option<&str>) -> io::Result<Todo> {
    let tile = home::show(term, focus, badge)?;
    let direct = |term: &mut Term, title, action| -> io::Result<Todo> {
        let model = models::pick(term, here, title)?;
        Ok(model.map(|m| (action, m, "auto")))
    };
    match tile {
        Tile::Console => direct(
            term,
            "Pick a model to watch in the console",
            Action::Console,
        ),
        Tile::Chat => direct(term, "Pick a model to chat with", Action::Chat),
        Tile::Api => direct(term, "Pick a model to serve to your apps", Action::Serve),
        Tile::Bench => direct(term, "Pick a model to measure", Action::Bench),
        Tile::Models => browse(term, here),
        Tile::Doctor => {
            term.suspend(|| {
                if let Err(e) = crate::doctor::run() {
                    crate::report(&*e);
                }
                wait();
            })?;
            Ok(None)
        }
        Tile::Settings => {
            tui::settings::show(term, here)?;
            Ok(None)
        }
        Tile::More => {
            if let Some(args) = tui::commands::pick(term, here)? {
                let chat = args.get(1).is_some_and(|c| c == "chat");
                term.suspend(|| {
                    if let Err(e) = crate::launch(args) {
                        crate::report(&*e);
                    }
                    if !chat {
                        wait();
                    }
                })?;
            }
            Ok(None)
        }
        Tile::Update => {
            term.suspend(|| {
                if let Err(e) = crate::update::run(false) {
                    crate::report(&*e);
                }
                wait();
            })?;
            Ok(None)
        }
    }
}

/// The model list, then what to do with the model picked.
fn browse(term: &mut Term, here: &Here) -> io::Result<Todo> {
    let devices = here.devices();
    loop {
        let Some(model) = models::pick(term, here, "Models on this computer")? else {
            return Ok(None);
        };
        let mut device = 0;
        loop {
            match tui::actions::choose(term, &model, &devices, &mut device)? {
                None => break,
                Some(Action::Info) => {
                    if let tui::Target::Disk(path) = &model.target {
                        term.suspend(|| {
                            if let Err(e) = crate::info::print(path) {
                                crate::report(&*e);
                            }
                            wait();
                        })?;
                    }
                }
                Some(action) => return Ok(Some((action, model, devices[device]))),
            }
        }
    }
}

/// Runs `action` on `model` in the normal terminal, then waits for a key
/// unless it was a chat, which ends when the user leaves it.
fn launch(action: Action, model: &Model, device: &str) {
    let mut keys = None;
    let mut run = || -> Result<()> {
        let path = tui::fetch(model)?;
        let command = match action {
            Action::Chat => "chat",
            Action::Serve | Action::Console => "serve",
            Action::Bench => "bench",
            Action::Info => "info",
        };
        let mut args = vec![
            "kinetic".to_owned(),
            command.to_owned(),
            path.to_string_lossy().into_owned(),
        ];
        if device != "auto" {
            args.extend(["--device".to_owned(), device.to_owned()]);
        }
        if command == "serve" {
            let port = free_port();
            args.extend(["--port".to_owned(), port.to_string()]);
            if action == Action::Console {
                args.push("--open".to_owned());
            }
            let url = browser::console_url((Ipv4Addr::LOCALHOST, port).into());
            let desktop = browser::desktop();
            println!("{}", addresses(port, &url, action, desktop));
            if desktop {
                keys = Some(ServeKeys::start(url));
            }
        }
        crate::launch(args)
    };
    if let Err(e) = run() {
        crate::report(&*e);
    }
    match keys {
        Some(keys) => keys.wait(),
        None if action != Action::Chat => wait(),
        None => {}
    }
}

/// What the screen of a server on `port` says while its model loads: the
/// addresses for apps and for the console at `url`, and the keys.
fn addresses(port: u16, url: &str, action: Action, desktop: bool) -> String {
    let api = format!("http://127.0.0.1:{port}");
    let apps = format!(
        "Apps take {api}/v1 as an OpenAI-compatible base URL, or {api} if made\nfor Ollama."
    );
    let head = match (action, desktop) {
        (Action::Console, true) => format!(
            "The console opens in your browser once the model is loaded:\n\n    {url}\n\n{apps}"
        ),
        (Action::Console, false) => {
            format!(
                "Open the console in a browser once the model is loaded:\n\n    {url}\n\n{apps}"
            )
        }
        _ => format!(
            "Paste this address into OpenCode, Open WebUI or any app that takes an\n\
             OpenAI-compatible base URL:\n\n    {api}/v1\n\n\
             Apps made for Ollama take {api}. The console, in a browser: {url}"
        ),
    };
    let keys = match desktop {
        true => "o opens the console   Ctrl+C stops the server",
        false => "Ctrl+C stops the server",
    };
    format!("\n{head}\n\n{keys}\n")
}

/// Keys read while a server runs in the terminal: `o` opens the console,
/// Ctrl+C stops the server, and once it has stopped any key goes back.
struct ServeKeys {
    stopped: Arc<AtomicBool>,
    reader: JoinHandle<()>,
}

impl ServeKeys {
    fn start(url: String) -> Self {
        let stopped = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&stopped);
        let reader = thread::spawn(move || loop {
            match console::read_key() {
                None => return,
                // reading a key turns signals off, so Ctrl+C arrives here
                Some(3) => std::process::exit(130),
                Some(_) if done.load(Ordering::Relaxed) => return,
                Some(b'o' | b'O') => {
                    browser::open(&url);
                }
                Some(_) => {}
            }
        });
        Self { stopped, reader }
    }

    /// Waits for the key that goes back to Kinetic, once the server stopped.
    fn wait(self) {
        self.stopped.store(true, Ordering::Relaxed);
        println!("\nPress any key to go back to Kinetic.");
        let _ = self.reader.join();
    }
}

/// 8080, or the first port after it nothing listens on.
fn free_port() -> u16 {
    (8080..8180)
        .find(|&p| TcpListener::bind(("127.0.0.1", p)).is_ok())
        .unwrap_or(8080)
}

fn wait() {
    println!("\nPress any key to go back to Kinetic.");
    console::read_key();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_serve_screen_shows_both_addresses() {
        let url = "http://127.0.0.1:8081/console/";
        for action in [Action::Serve, Action::Console] {
            for desktop in [true, false] {
                let text = addresses(8081, url, action, desktop);
                assert!(text.contains(url), "{action:?} {desktop}");
                assert!(text.contains("http://127.0.0.1:8081/v1"), "{action:?}");
                assert!(text.contains("Ctrl+C stops"), "{action:?}");
                assert_eq!(text.contains("o opens the console"), desktop);
                let opens = text.contains("opens in your browser");
                assert_eq!(opens, action == Action::Console && desktop);
            }
        }
    }
}
