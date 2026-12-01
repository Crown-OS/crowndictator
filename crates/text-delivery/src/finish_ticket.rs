//! Decides who wins when a caller stops waiting for a finish that another
//! thread is about to carry out, such as [`crate::Delivery::finish`].

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const WAITING: u8 = 0;
const STARTED: u8 = 1;
const ABANDONED: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Abandoned {
    /// The other thread had not started the finish, and now never will.
    BeforeStart,
    /// The other thread already started the finish.
    AfterStart,
}

/// Shared by the caller and the thread that carries out one finish.
#[derive(Clone, Default)]
pub struct FinishTicket(Arc<AtomicU8>);

impl FinishTicket {
    /// The thread starts the finish. `false` when the caller already stopped
    /// waiting: then the thread must not carry it out.
    #[must_use]
    pub fn start(&self) -> bool {
        self.0
            .compare_exchange(WAITING, STARTED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// The caller stops waiting.
    #[must_use]
    pub fn abandon(&self) -> Abandoned {
        match self
            .0
            .compare_exchange(WAITING, ABANDONED, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => Abandoned::BeforeStart,
            Err(_) => Abandoned::AfterStart,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finish_abandoned_first_never_starts() {
        let ticket = FinishTicket::default();
        assert_eq!(ticket.abandon(), Abandoned::BeforeStart);
        assert!(!ticket.clone().start());
    }

    #[test]
    fn a_started_finish_is_abandoned_after_its_start() {
        let ticket = FinishTicket::default();
        assert!(ticket.clone().start());
        assert_eq!(ticket.abandon(), Abandoned::AfterStart);
    }
}
