#[derive(Debug, thiserror::Error)]
pub enum DeliveryError {
    #[error("connect to the Wayland display: {0}")]
    Connect(#[from] wayland_client::ConnectError),
    #[error("read the Wayland globals: {0}")]
    Globals(#[from] wayland_client::globals::GlobalError),
    #[error("the compositor has no wl_seat")]
    NoSeat,
    #[error("start the delivery thread: {0}")]
    Io(#[from] std::io::Error),
}
