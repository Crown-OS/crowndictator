#[derive(Debug, thiserror::Error)]
pub enum DeliveryError {
    #[error("connect to the Wayland display: {0}")]
    Connect(#[from] wayland_client::ConnectError),
    #[error("read the Wayland globals: {0}")]
    Globals(#[from] wayland_client::globals::GlobalError),
    #[error("the compositor has no wl_seat")]
    NoSeat,
    #[error("make the wake descriptor of the delivery thread: {0}")]
    WakeDescriptor(std::io::Error),
    #[error("start the delivery thread: {0}")]
    Thread(std::io::Error),
}
