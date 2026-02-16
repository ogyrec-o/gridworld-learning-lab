#![forbid(unsafe_code)]

mod env;
mod metrics;
mod qlearn;
mod render;
mod types;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};

use crate::qlearn::{QTableBin, Trainer};
use crate::types::{EnvConfig, QLearnConfig, RenderConfig, RunConfig};

#[derive(Parser, Debug)]
#[command(name = "gridworld-learning-lab")]
#[command(about = "Minimal Gridworld + tabular Q-learning demo (metrics + GIFs)", long_about = None)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Train a Q-learning agent and save metrics + policy to disk.
    Train(TrainArgs),
    /// Run a short rollout and render it as a GIF (random or learned policy).
    Demo(DemoArgs),
}

#[derive(Args, Debug, Clone)]
struct CommonEnvArgs {
    /// Grid width (cells).
    #[arg(long, default_value_t = 24)]
    width: u32,

    /// Grid height (cells).
    #[arg(long, default_value_t = 24)]
    height: u32,

    /// Goal zone width in columns (rightmost columns).
    #[arg(long, default_value_t = 4)]
    goal_zone_width: u32,

    /// Episode max steps (caps rollout frames too).
    #[arg(long, default_value_t = 96)]
    max_steps: u32,

    /// Optional shaping: +0.02 if x increases, -0.02 if x decreases.
    #[arg(long, default_value_t = false)]
    shaping: bool,

    /// Optional obstacles: random walls with fixed world seed.
    #[arg(long, default_value_t = false)]
    obstacles: bool,

    /// Wall density when obstacles are enabled (fraction of non-goal cells).
    #[arg(long, default_value_t = 0.08)]
    wall_density: f32,

    /// World seed (used for deterministic wall layout if obstacles enabled).
    /// Defaults to `--seed` for train, and to `--seed` for demo when no config is loaded.
    #[arg(long)]
    world_seed: Option<u64>,
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[command(flatten)]
    env: CommonEnvArgs,

    /// Training episodes.
    #[arg(long, default_value_t = 5000)]
    episodes: u32,

    /// RNG seed for training (action exploration + episode starts).
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Output directory (will be created).
    #[arg(long, default_value = "runs/latest")]
    out: PathBuf,

    /// Learning rate alpha.
    #[arg(long, default_value_t = 0.15)]
    alpha: f32,

    /// Discount gamma.
    #[arg(long, default_value_t = 0.98)]
    gamma: f32,

    /// Print progress every N episodes.
    #[arg(long, default_value_t = 100)]
    log_every: u32,

    /// Rolling window size for success-rate reporting.
    #[arg(long, default_value_t = 200)]
    window: usize,
}

#[derive(Args, Debug)]
struct DemoArgs {
    /// Path to a learned policy (qtable.bin). If provided, config is auto-loaded from sibling `config.json` when present.
    #[arg(long)]
    policy: Option<PathBuf>,

    /// Use a random policy instead of a learned one.
    #[arg(long, default_value_t = false, conflicts_with = "policy")]
    random: bool,

    /// Episodes to roll out into a single GIF (kept small; default 1).
    #[arg(long, default_value_t = 1)]
    episodes: u32,

    /// RNG seed for demo episode starts (and random policy actions).
    #[arg(long, default_value_t = 2)]
    seed: u64,

    /// Output GIF path.
    #[arg(long)]
    gif: PathBuf,

    /// Optional explicit config path (overrides auto-load).
    #[arg(long)]
    config: Option<PathBuf>,

    #[command(flatten)]
    env_overrides: DemoEnvOverrides,

    #[command(flatten)]
    render_overrides: DemoRenderOverrides,
}

#[derive(Args, Debug, Default, Clone)]
struct DemoEnvOverrides {
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    height: Option<u32>,
    #[arg(long)]
    goal_zone_width: Option<u32>,
    #[arg(long)]
    max_steps: Option<u32>,
    #[arg(long)]
    shaping: bool,
    #[arg(long)]
    obstacles: bool,
    #[arg(long)]
    wall_density: Option<f32>,
    #[arg(long)]
    world_seed: Option<u64>,
}

#[derive(Args, Debug, Default, Clone)]
struct DemoRenderOverrides {
    /// Cell size in pixels.
    #[arg(long)]
    cell_px: Option<u32>,
    /// GIF delay per frame (centiseconds). Example: 6 => 60ms.
    #[arg(long)]
    gif_delay_cs: Option<u16>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Train(args) => cmd_train(args),
        Command::Demo(args) => cmd_demo(args),
    }
}

fn cmd_train(args: TrainArgs) -> Result<()> {
    let world_seed = args.env.world_seed.unwrap_or(args.seed);

    let env_cfg = EnvConfig {
        width: args.env.width,
        height: args.env.height,
        goal_zone_width: args.env.goal_zone_width,
        max_steps: args.env.max_steps,
        shaping: args.env.shaping,
        obstacles: args.env.obstacles,
        wall_density: args.env.wall_density,
        world_seed,
    };

    let q_cfg = QLearnConfig {
        alpha: args.alpha,
        gamma: args.gamma,
        epsilon_start: 1.0,
        epsilon_end: 0.05,
        epsilon_decay_frac: 0.70,
    };

    let render_cfg = RenderConfig {
        cell_px: 10,
        gif_delay_cs: 6,
    };

    let run_cfg = RunConfig {
        env: env_cfg,
        qlearn: q_cfg,
        render: render_cfg,
        train_seed: args.seed,
        train_episodes: args.episodes,
    };

    prepare_out_dir(&args.out)?;
    let trainer = Trainer::new(run_cfg.clone())?;
    trainer.train(&args.out, args.log_every, args.window)?;

    println!();
    println!("Saved:");
    println!("  - {}", args.out.join("metrics.csv").display());
    println!("  - {}", args.out.join("qtable.bin").display());
    println!("  - {}", args.out.join("config.json").display());
    Ok(())
}

fn cmd_demo(args: DemoArgs) -> Result<()> {
    if args.episodes == 0 {
        anyhow::bail!("--episodes must be >= 1");
    }

    // Load policy (optional) and config (optional).
    let (mut run_cfg, policy) = if let Some(policy_path) = &args.policy {
        let q = QTableBin::load(policy_path)
            .with_context(|| format!("failed to load policy from {}", policy_path.display()))?;

        let cfg_path = args
            .config
            .clone()
            .or_else(|| sibling_config_path(policy_path));

        let cfg = if let Some(cfg_path) = cfg_path {
            match load_run_config(&cfg_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!(
                        "warning: failed to load config at {}: {e:#}. Falling back to defaults/overrides.",
                        cfg_path.display()
                    );
                    default_run_config_for_demo(args.seed)
                }
            }
        } else {
            default_run_config_for_demo(args.seed)
        };

        (cfg, Some(q))
    } else {
        (default_run_config_for_demo(args.seed), None)
    };

    apply_demo_overrides(
        &mut run_cfg,
        &args.env_overrides,
        &args.render_overrides,
        args.seed,
    );

    // If policy exists, sanity-check dimensions.
    if let Some(q) = &policy {
        run_cfg.env.validate()?;
        let expected_states = (run_cfg.env.width as usize) * (run_cfg.env.height as usize);
        if q.width != run_cfg.env.width || q.height != run_cfg.env.height {
            anyhow::bail!(
                "policy grid {}x{} does not match config grid {}x{}",
                q.width,
                q.height,
                run_cfg.env.width,
                run_cfg.env.height
            );
        }
        if q.q.len() != expected_states * (q.num_actions as usize) {
            anyhow::bail!("policy qtable length is inconsistent with config dimensions");
        }
    }

    // Ensure output dir exists.
    if let Some(parent) = args.gif.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    // Run rollout(s) and render gif.
    render::rollout_to_gif(
        &run_cfg,
        policy.as_ref(),
        args.random,
        args.episodes,
        args.seed,
        &args.gif,
    )?;

    println!("Wrote GIF: {}", args.gif.display());
    Ok(())
}

fn prepare_out_dir(out: &Path) -> Result<()> {
    fs::create_dir_all(out).with_context(|| format!("failed to create {}", out.display()))?;
    Ok(())
}

fn sibling_config_path(policy_path: &Path) -> Option<PathBuf> {
    let dir = policy_path.parent()?;
    Some(dir.join("config.json"))
}

fn load_run_config(path: &Path) -> Result<RunConfig> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let cfg: RunConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse JSON {}", path.display()))?;
    Ok(cfg)
}

fn default_run_config_for_demo(seed: u64) -> RunConfig {
    RunConfig {
        env: EnvConfig {
            width: 24,
            height: 24,
            goal_zone_width: 4,
            max_steps: 96,
            shaping: false,
            obstacles: false,
            wall_density: 0.08,
            world_seed: seed,
        },
        qlearn: QLearnConfig {
            alpha: 0.15,
            gamma: 0.98,
            epsilon_start: 1.0,
            epsilon_end: 0.05,
            epsilon_decay_frac: 0.70,
        },
        render: RenderConfig {
            cell_px: 10,
            gif_delay_cs: 6,
        },
        train_seed: seed,
        train_episodes: 0,
    }
}

fn apply_demo_overrides(
    cfg: &mut RunConfig,
    env_ovr: &DemoEnvOverrides,
    ren_ovr: &DemoRenderOverrides,
    seed: u64,
) {
    if let Some(w) = env_ovr.width {
        cfg.env.width = w;
    }
    if let Some(h) = env_ovr.height {
        cfg.env.height = h;
    }
    if let Some(g) = env_ovr.goal_zone_width {
        cfg.env.goal_zone_width = g;
    }
    if let Some(ms) = env_ovr.max_steps {
        cfg.env.max_steps = ms;
    }
    if env_ovr.shaping {
        cfg.env.shaping = true;
    }
    if env_ovr.obstacles {
        cfg.env.obstacles = true;
    }
    if let Some(d) = env_ovr.wall_density {
        cfg.env.wall_density = d;
    }
    if let Some(ws) = env_ovr.world_seed {
        cfg.env.world_seed = ws;
    } else {
        // Keep existing; if we didn't load from disk and it's zero, default to demo seed.
        if cfg.env.world_seed == 0 {
            cfg.env.world_seed = seed;
        }
    }

    if let Some(px) = ren_ovr.cell_px {
        cfg.render.cell_px = px.max(1);
    }
    if let Some(d) = ren_ovr.gif_delay_cs {
        cfg.render.gif_delay_cs = d.max(1);
    }
}
