//! Where the recognition thread shows the text while the user speaks.

use text_delivery::{Delivery, Outcome};

pub trait LiveText {
    fn begin(&self);
    fn update(&self, newly_stable: &str, unstable: &str);
    fn finish(&self, newly_stable: &str) -> Outcome;
    fn cancel(&self);
}

impl LiveText for Delivery {
    fn begin(&self) {
        Delivery::begin(self);
    }

    fn update(&self, newly_stable: &str, unstable: &str) {
        Delivery::update(self, newly_stable, unstable);
    }

    fn finish(&self, newly_stable: &str) -> Outcome {
        Delivery::finish(self, newly_stable)
    }

    fn cancel(&self) {
        Delivery::cancel(self);
    }
}
