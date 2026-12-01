//! Live dictation text into the focused Wayland text field.
//!
//! A [`Delivery`] owns a Wayland connection on its own thread. Per utterance
//! it is given text in two parts: settled words, which are sent once, and a
//! guess after them, which every update replaces. See [`wayland_state`] for
//! where the text goes.

mod error;
mod finish_ticket;
mod input_method;
mod keyboard_edit;
mod keymap;
mod text_diff;
mod utils;
mod virtual_keyboard;
mod wayland_state;

use std::os::fd::{AsFd, OwnedFd};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::Duration;

use rustix::event::{EventfdFlags, PollFd, PollFlags, eventfd, poll};
use wayland_client::Connection;
use wayland_client::globals::registry_queue_init;

pub use error::DeliveryError;
pub use finish_ticket::{Abandoned, FinishTicket};
use utils::flush::flush_all;
use wayland_state::WaylandState;

/// Longer than any compositor round trip; shorter than a user notices.
const FINISH_TIMEOUT: Duration = Duration::from_secs(2);

/// What happened to an utterance's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Delivered,
    /// No protocol reached the focused window; the caller can deliver `text`
    /// some other way.
    NoTextField {
        text: String,
    },
    /// Focus moved away while the user spoke, and the rest was dropped.
    FocusLost,
    /// The text did not reach the field, or it is not known whether it did.
    Failed(DeliveryFailure),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryFailure {
    /// The keyboard could not type the last text.
    Typing,
    /// The Wayland connection failed before the last text was sent.
    Connection,
    /// The delivery thread did not start the finish in time. It now takes
    /// back what the utterance showed.
    TimedOut,
    /// The delivery thread started the finish but did not answer in time.
    Unconfirmed,
    /// The delivery thread has stopped.
    Stopped,
}

enum Command {
    Begin,
    Update {
        newly_stable: String,
        unstable: String,
    },
    Finish {
        newly_stable: String,
        ticket: FinishTicket,
        reply: Sender<Outcome>,
    },
    Cancel,
}

pub struct Delivery {
    commands: Option<Sender<Command>>,
    wake: OwnedFd,
    thread: Option<JoinHandle<()>>,
}

impl Delivery {
    pub fn connect() -> Result<Self, DeliveryError> {
        let connection = Connection::connect_to_env()?;
        let (globals, queue) = registry_queue_init::<WaylandState>(&connection)?;
        let state = WaylandState::new(&globals, &queue.handle())?;
        let wake = eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK)
            .map_err(|error| DeliveryError::WakeDescriptor(error.into()))?;
        let thread_wake = wake.try_clone().map_err(DeliveryError::WakeDescriptor)?;
        let (commands, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("text-delivery".into())
            .spawn(move || {
                if let Err(error) = run(&connection, queue, state, &receiver, &thread_wake) {
                    log::error!("delivery: the Wayland connection stopped: {error}");
                }
            })
            .map_err(DeliveryError::Thread)?;
        Ok(Self {
            commands: Some(commands),
            wake,
            thread: Some(thread),
        })
    }

    /// The user started speaking. Text is not shown until the first update.
    pub fn begin(&self) {
        self.send(Command::Begin);
    }

    pub fn update(&self, newly_stable: &str, unstable: &str) {
        self.send(Command::Update {
            newly_stable: newly_stable.to_owned(),
            unstable: unstable.to_owned(),
        });
    }

    /// The last text of the utterance, all of it settled.
    pub fn finish(&self, newly_stable: &str) -> Outcome {
        let (reply, outcome) = mpsc::channel();
        let ticket = FinishTicket::default();
        self.send(Command::Finish {
            newly_stable: newly_stable.to_owned(),
            ticket: ticket.clone(),
            reply,
        });
        wait(&outcome, &ticket)
    }

    /// Takes back what this utterance showed.
    pub fn cancel(&self) {
        self.send(Command::Cancel);
    }

    fn send(&self, command: Command) {
        if let Some(commands) = &self.commands
            && commands.send(command).is_ok()
        {
            let _ = rustix::io::write(&self.wake, &1u64.to_ne_bytes());
        }
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        self.commands = None;
        let _ = rustix::io::write(&self.wake, &1u64.to_ne_bytes());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn wait(outcome: &Receiver<Outcome>, ticket: &FinishTicket) -> Outcome {
    match outcome.recv_timeout(FINISH_TIMEOUT) {
        Ok(outcome) => outcome,
        Err(RecvTimeoutError::Disconnected) => Outcome::Failed(DeliveryFailure::Stopped),
        Err(RecvTimeoutError::Timeout) => match ticket.abandon() {
            Abandoned::BeforeStart => Outcome::Failed(DeliveryFailure::TimedOut),
            Abandoned::AfterStart => outcome
                .try_recv()
                .unwrap_or(Outcome::Failed(DeliveryFailure::Unconfirmed)),
        },
    }
}

/// Dispatches Wayland events and commands until the [`Delivery`] is dropped.
fn run(
    connection: &Connection,
    mut queue: wayland_client::EventQueue<WaylandState>,
    mut state: WaylandState,
    commands: &Receiver<Command>,
    wake: &OwnedFd,
) -> Result<(), wayland_client::DispatchError> {
    let mut drained = [0u8; 8];
    loop {
        queue.dispatch_pending(&mut state)?;
        flush_all(connection).map_err(wayland_client::DispatchError::Backend)?;
        if let Some(guard) = queue.prepare_read() {
            let wayland_ready = {
                let connection_fd = guard.connection_fd();
                let wake_fd = wake.as_fd();
                let mut fds = [
                    PollFd::new(&connection_fd, PollFlags::IN),
                    PollFd::new(&wake_fd, PollFlags::IN),
                ];
                match poll(&mut fds, None) {
                    Ok(_) => !fds[0].revents().is_empty(),
                    Err(rustix::io::Errno::INTR) => false,
                    Err(error) => {
                        log::error!("delivery: poll failed: {error}");
                        return Ok(());
                    }
                }
            };
            if wayland_ready
                && let Err(error) = guard.read()
                && !matches!(&error, wayland_client::backend::WaylandError::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock)
            {
                return Err(wayland_client::DispatchError::Backend(error));
            }
        }
        let _ = rustix::io::read(wake, &mut drained);
        loop {
            match commands.try_recv() {
                Ok(command) => {
                    queue.dispatch_pending(&mut state)?;
                    handle(connection, &mut state, command);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    state.cancel();
                    let _ = flush_all(connection);
                    return Ok(());
                }
            }
        }
    }
}

fn handle(connection: &Connection, state: &mut WaylandState, command: Command) {
    match command {
        Command::Begin => state.begin(),
        Command::Update {
            newly_stable,
            unstable,
        } => state.update(&newly_stable, &unstable),
        Command::Finish {
            newly_stable,
            ticket,
            reply,
        } => {
            if !ticket.start() {
                log::warn!("delivery: the finish came too late; the utterance is taken back");
                state.cancel();
                return;
            }
            let outcome = state.finish(&newly_stable);
            let outcome = match flush_all(connection) {
                Ok(()) => outcome,
                Err(error) => {
                    log::error!("delivery: the last text was not sent: {error}");
                    Outcome::Failed(DeliveryFailure::Connection)
                }
            };
            let _ = reply.send(outcome);
        }
        Command::Cancel => state.cancel(),
    }
}
