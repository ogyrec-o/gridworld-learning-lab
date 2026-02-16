#![forbid(unsafe_code)]

use crate::env::{Gridworld, Pos};
use crate::qlearn::QTableBin;
use crate::types::{Action, NUM_ACTIONS, RunConfig};
use anyhow::{Context, Result};
use gif::{Encoder, Frame, Repeat};
use image::{ImageBuffer, Rgba};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use std::fs;
use std::io::BufWriter;
use std::path::Path;

const BG: [u8; 4] = [240, 240, 240, 255]; // light gray
const GOAL: [u8; 4] = [120, 220, 120, 255]; // green
const AGENT: [u8; 4] = [220, 70, 70, 255]; // red
const WALL: [u8; 4] = [60, 60, 60, 255]; // dark

pub fn rollout_to_gif(
    run_cfg: &RunConfig,
    policy: Option<&QTableBin>,
    random_policy: bool,
    episodes: u32,
    demo_seed: u64,
    gif_path: &Path,
) -> Result<()> {
    run_cfg.validate()?;

    let mut env = Gridworld::new(run_cfg.env.clone())?;
    let mut rng = ChaCha8Rng::seed_from_u64(demo_seed);

    let cell_px = run_cfg.render.cell_px;
    let w_px = run_cfg.env.width * cell_px;
    let h_px = run_cfg.env.height * cell_px;

    anyhow::ensure!(w_px <= u16::MAX as u32, "rendered width too large for GIF");
    anyhow::ensure!(h_px <= u16::MAX as u32, "rendered height too large for GIF");

    if let Some(parent) = gif_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let f = fs::File::create(gif_path)
        .with_context(|| format!("failed to create {}", gif_path.display()))?;
    let mut enc = Encoder::new(BufWriter::new(f), w_px as u16, h_px as u16, &[])
        .context("failed to create GIF encoder")?;
    enc.set_repeat(Repeat::Infinite).ok();

    for ep in 0..episodes {
        // Reset episode.
        let mut state = env.reset(&mut rng)?;

        // Initial frame.
        write_env_frame(&mut enc, &env, run_cfg, run_cfg.render.gif_delay_cs)?;

        // Rollout.
        for _ in 0..run_cfg.env.max_steps {
            let a = match (random_policy, policy) {
                (true, _) | (_, None) => {
                    let idx = rng.gen_range(0..NUM_ACTIONS);
                    Action::from_index(idx)
                }
                (false, Some(p)) => Action::from_index(p.best_action_greedy(state)),
            };

            let out = env.step(a);
            state = out.next_state;

            write_env_frame(&mut enc, &env, run_cfg, run_cfg.render.gif_delay_cs)?;

            if out.done {
                // Small pause at terminal state without blowing up duration.
                for _ in 0..3 {
                    write_env_frame(&mut enc, &env, run_cfg, run_cfg.render.gif_delay_cs)?;
                }
                break;
            }
        }

        // Separator pause between episodes (if multiple).
        if episodes > 1 && ep + 1 < episodes {
            for _ in 0..3 {
                write_env_frame(&mut enc, &env, run_cfg, run_cfg.render.gif_delay_cs)?;
            }
        }
    }

    Ok(())
}

fn write_env_frame(
    enc: &mut Encoder<BufWriter<fs::File>>,
    env: &Gridworld,
    cfg: &RunConfig,
    delay_cs: u16,
) -> Result<()> {
    let rgba = render_rgba(env, cfg)?;
    let mut rgba_bytes = rgba.into_raw();

    let mut frame = Frame::from_rgba_speed(
        (cfg.env.width * cfg.render.cell_px) as u16,
        (cfg.env.height * cfg.render.cell_px) as u16,
        &mut rgba_bytes,
        10,
    );
    frame.delay = delay_cs;
    enc.write_frame(&frame)
        .context("failed to write gif frame")?;
    Ok(())
}

fn render_rgba(env: &Gridworld, cfg: &RunConfig) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    let cell_px = cfg.render.cell_px;
    let w_px = cfg.env.width * cell_px;
    let h_px = cfg.env.height * cell_px;

    let mut img = ImageBuffer::from_pixel(w_px, h_px, Rgba(BG));

    // Goal zone.
    let gx0 = cfg.env.width - cfg.env.goal_zone_width;
    for y in 0..cfg.env.height {
        for x in gx0..cfg.env.width {
            fill_cell(&mut img, x, y, cell_px, GOAL);
        }
    }

    // Walls.
    if cfg.env.obstacles {
        for y in 0..cfg.env.height {
            for x in 0..cfg.env.width {
                if env.is_wall(x, y) {
                    fill_cell(&mut img, x, y, cell_px, WALL);
                }
            }
        }
    }

    // Agent.
    let Pos { x, y } = env.agent_pos();
    fill_cell(&mut img, x, y, cell_px, AGENT);

    Ok(img)
}

fn fill_cell(
    img: &mut ImageBuffer<Rgba<u8>, Vec<u8>>,
    x: u32,
    y: u32,
    cell_px: u32,
    color: [u8; 4],
) {
    let x0 = x * cell_px;
    let y0 = y * cell_px;
    let x1 = x0 + cell_px;
    let y1 = y0 + cell_px;

    for py in y0..y1 {
        for px in x0..x1 {
            img.put_pixel(px, py, Rgba(color));
        }
    }
}
