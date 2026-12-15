//! The console's address, and the default browser, opened only where
//! someone sits at a desktop to see it.

use std::ffi::OsString;
use std::io::IsTerminal;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::process::{Command, Stdio};

/// The console of a server listening on `addr`; one listening on every
/// address is reached through this computer's own.
pub fn console_url(mut addr: SocketAddr) -> String {
    if addr.ip().is_unspecified() {
        addr.set_ip(match addr.ip() {
            IpAddr::V4(_) => Ipv4Addr::LOCALHOST.into(),
            IpAddr::V6(_) => Ipv6Addr::LOCALHOST.into(),
        });
    }
    format!("http://{addr}/console/")
}

/// Whether a browser opened now would show on a screen in front of the
/// user: output goes to a terminal, the session is not over SSH, and on
/// Linux and the BSDs a display server is running.
pub fn desktop() -> bool {
    let needs_display = cfg!(not(any(windows, target_os = "macos")));
    std::io::stdout().is_terminal() && has_display(needs_display, |k| std::env::var_os(k))
}

fn has_display(needs_display: bool, var: impl Fn(&str) -> Option<OsString>) -> bool {
    let set = |k: &str| var(k).is_some_and(|v| !v.is_empty());
    if set("SSH_CONNECTION") || set("SSH_TTY") {
        return false;
    }
    !needs_display || set("DISPLAY") || set("WAYLAND_DISPLAY")
}

/// Opens `url` in the default browser when there is a [`desktop`];
/// whether an opener started.
pub fn open(url: &str) -> bool {
    if !desktop() {
        return false;
    }
    let mut command = opener(url);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    match command.spawn() {
        Ok(mut child) => {
            std::thread::spawn(move || child.wait());
            true
        }
        Err(_) => false,
    }
}

#[cfg(windows)]
fn opener(url: &str) -> Command {
    let mut command = Command::new("cmd");
    command.args(["/c", "start", "", url]);
    command
}

#[cfg(target_os = "macos")]
fn opener(url: &str) -> Command {
    let mut command = Command::new("open");
    command.arg(url);
    command
}

#[cfg(not(any(windows, target_os = "macos")))]
fn opener(url: &str) -> Command {
    let mut command = Command::new("xdg-open");
    command.arg(url);
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |k| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| v.into())
        }
    }

    #[test]
    fn the_console_is_on_the_listening_address() {
        let url = |a: &str| console_url(a.parse().unwrap());
        assert_eq!(url("127.0.0.1:8080"), "http://127.0.0.1:8080/console/");
        assert_eq!(url("192.168.1.4:9000"), "http://192.168.1.4:9000/console/");
        assert_eq!(url("0.0.0.0:8081"), "http://127.0.0.1:8081/console/");
        assert_eq!(url("[::]:8080"), "http://[::1]:8080/console/");
    }

    #[test]
    fn ssh_sessions_never_get_a_browser() {
        for needs_display in [false, true] {
            let ssh = [
                ("SSH_CONNECTION", "10.0.0.2 51000 10.0.0.1 22"),
                ("DISPLAY", ":0"),
            ];
            assert!(!has_display(needs_display, env(&ssh)));
            let tty = [("SSH_TTY", "/dev/pts/1"), ("WAYLAND_DISPLAY", "wayland-0")];
            assert!(!has_display(needs_display, env(&tty)));
        }
    }

    #[test]
    fn linux_needs_a_display_server() {
        assert!(!has_display(true, env(&[])));
        assert!(!has_display(true, env(&[("DISPLAY", "")])));
        assert!(has_display(true, env(&[("DISPLAY", ":0")])));
        assert!(has_display(true, env(&[("WAYLAND_DISPLAY", "wayland-0")])));
        assert!(has_display(false, env(&[])));
        assert!(has_display(false, env(&[("SSH_TTY", "")])));
    }
}
