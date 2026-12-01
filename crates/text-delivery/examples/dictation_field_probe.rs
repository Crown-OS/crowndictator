//! A live check of text-delivery in a nested compositor.
//!
//! `dictation_field_probe field` opens a window with a text-input-v3 field and
//! prints what the field gets: `enter`, then one `done preedit=… commit=…`
//! line for each state that the input method sends.
//!
//! `dictation_field_probe dictate finish|cancel` dictates "hello world" into
//! the focused field through [`Delivery`], then ends or takes back the
//! utterance, and prints the outcome.

use std::error::Error;
use std::io::Write;
use std::os::fd::AsFd;
use std::thread::sleep;
use std::time::Duration;

use rustix::fs::{MemfdFlags, memfd_create};
use text_delivery::Delivery;
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::protocol::wl_shm::{Format, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, delegate_noop};
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3::{self, ZwpTextInputV3};
use wayland_protocols::xdg::shell::client::xdg_surface::{self, XdgSurface};
use wayland_protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base::{self, XdgWmBase};

const SIDE: i32 = 200;
const BYTES_PER_PIXEL: i32 = 4;
const SETTLE: Duration = Duration::from_millis(400);

type ProbeResult = Result<(), Box<dyn Error>>;

fn main() -> ProbeResult {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["field"] => run_field(),
        ["dictate", ending @ ("finish" | "cancel")] => dictate(ending),
        _ => Err("usage: dictation_field_probe field | dictate finish|cancel".into()),
    }
}

fn dictate(ending: &str) -> ProbeResult {
    let delivery = Delivery::connect()?;
    delivery.begin();
    sleep(SETTLE);
    delivery.update("hello ", "wor");
    sleep(SETTLE);
    delivery.update("", "world");
    sleep(SETTLE);
    if ending == "finish" {
        println!("outcome {:?}", delivery.finish("world"));
    } else {
        delivery.cancel();
        sleep(SETTLE);
        println!("cancelled");
    }
    Ok(())
}

#[derive(Default)]
struct Field {
    configured: bool,
    preedit: Option<String>,
    commit: Option<String>,
}

fn run_field() -> ProbeResult {
    let connection = Connection::connect_to_env()?;
    let (globals, mut queue) = registry_queue_init::<Field>(&connection)?;
    let handle = queue.handle();
    let compositor: WlCompositor = globals.bind(&handle, 4..=6, ())?;
    let shm: WlShm = globals.bind(&handle, 1..=1, ())?;
    let wm_base: XdgWmBase = globals.bind(&handle, 1..=6, ())?;
    let seat: WlSeat = globals.bind(&handle, 1..=1, ())?;
    let text_inputs: ZwpTextInputManagerV3 = globals.bind(&handle, 1..=1, ())?;

    let surface = compositor.create_surface(&handle, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &handle, ());
    let toplevel = xdg_surface.get_toplevel(&handle, ());
    toplevel.set_title("dictation field probe".into());
    surface.commit();
    let _text_input = text_inputs.get_text_input(&seat, &handle, ());

    let mut field = Field::default();
    while !field.configured {
        queue.blocking_dispatch(&mut field)?;
    }
    let buffer = white_buffer(&shm, &handle)?;
    surface.attach(Some(&buffer), 0, 0);
    surface.damage_buffer(0, 0, SIDE, SIDE);
    surface.commit();
    loop {
        queue.blocking_dispatch(&mut field)?;
    }
}

fn white_buffer(shm: &WlShm, handle: &QueueHandle<Field>) -> Result<WlBuffer, Box<dyn Error>> {
    let stride = SIDE * BYTES_PER_PIXEL;
    let size = stride * SIDE;
    let file = memfd_create("dictation-field", MemfdFlags::CLOEXEC)?;
    let mut writer = std::fs::File::from(file);
    writer.write_all(&vec![0xff; size as usize])?;
    let pool = shm.create_pool(writer.as_fd(), size, handle, ());
    let buffer = pool.create_buffer(0, SIDE, SIDE, stride, Format::Argb8888, handle, ());
    pool.destroy();
    Ok(buffer)
}

impl Dispatch<ZwpTextInputV3, ()> for Field {
    fn event(
        field: &mut Self,
        text_input: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_text_input_v3::Event::Enter { .. } => {
                text_input.enable();
                text_input.commit();
                println!("enter");
            }
            zwp_text_input_v3::Event::Leave { .. } => println!("leave"),
            zwp_text_input_v3::Event::PreeditString { text, .. } => field.preedit = text,
            zwp_text_input_v3::Event::CommitString { text } => field.commit = text,
            zwp_text_input_v3::Event::Done { .. } => {
                println!(
                    "done preedit={:?} commit={:?}",
                    field.preedit.take().unwrap_or_default(),
                    field.commit.take().unwrap_or_default()
                );
            }
            _ => {}
        }
    }
}

impl Dispatch<XdgSurface, ()> for Field {
    fn event(
        field: &mut Self,
        xdg_surface: &XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surface.ack_configure(serial);
            field.configured = true;
        }
    }
}

impl Dispatch<XdgWmBase, ()> for Field {
    fn event(
        _: &mut Self,
        wm_base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Field {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(Field: ignore WlCompositor);
delegate_noop!(Field: ignore WlSurface);
delegate_noop!(Field: ignore WlShm);
delegate_noop!(Field: ignore WlShmPool);
delegate_noop!(Field: ignore WlBuffer);
delegate_noop!(Field: ignore WlSeat);
delegate_noop!(Field: ignore XdgToplevel);
delegate_noop!(Field: ignore ZwpTextInputManagerV3);
