//! Sends every queued Wayland request, also when the socket is full for a
//! moment.

use rustix::event::{PollFd, PollFlags, poll};
use wayland_client::Connection;
use wayland_client::backend::WaylandError;

/// Flushes `connection`. A full socket (`WouldBlock`) waits until the
/// compositor reads, then the flush continues. Other errors are returned.
pub fn flush_all(connection: &Connection) -> Result<(), WaylandError> {
    loop {
        match connection.flush() {
            Err(WaylandError::Io(error)) if error.kind() == std::io::ErrorKind::WouldBlock => {
                wait_until_writable(connection)?;
            }
            flushed => return flushed,
        }
    }
}

fn wait_until_writable(connection: &Connection) -> Result<(), WaylandError> {
    let backend = connection.backend();
    let socket = backend.poll_fd();
    let mut fds = [PollFd::new(&socket, PollFlags::OUT)];
    match poll(&mut fds, None) {
        Ok(_) | Err(rustix::io::Errno::INTR) => Ok(()),
        Err(error) => Err(WaylandError::Io(error.into())),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use wayland_client::protocol::wl_callback::WlCallback;
    use wayland_client::{QueueHandle, delegate_noop};

    use super::*;

    struct NoEvents;
    delegate_noop!(NoEvents: ignore WlCallback);

    /// Queues requests until the socket to the compositor is full.
    fn fill_the_socket(
        connection: &Connection,
        queue: &QueueHandle<NoEvents>,
    ) -> std::io::Result<()> {
        let display = connection.display();
        for _ in 0..1_000 {
            for _ in 0..1_000 {
                display.sync(queue, ());
            }
            match connection.flush() {
                Ok(()) => {}
                Err(WaylandError::Io(error)) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    return Ok(());
                }
                Err(error) => return Err(std::io::Error::other(error.to_string())),
            }
        }
        Err(std::io::Error::other("the socket never filled"))
    }

    #[test]
    fn a_full_socket_is_flushed_when_the_compositor_reads() -> std::io::Result<()> {
        let (client, mut compositor) = UnixStream::pair()?;
        let connection = Connection::from_socket(client)
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        let queue = connection.new_event_queue::<NoEvents>();
        fill_the_socket(&connection, &queue.handle())?;

        let reader = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            let mut received = Vec::new();
            compositor
                .read_to_end(&mut received)
                .map(|_| received.len())
        });
        let flushed = flush_all(&connection);
        drop(queue);
        drop(connection);
        assert!(flushed.is_ok(), "{flushed:?}");
        let received = reader
            .join()
            .map_err(|_| std::io::Error::other("the reader panicked"))??;
        assert!(received > 0);
        Ok(())
    }
}
