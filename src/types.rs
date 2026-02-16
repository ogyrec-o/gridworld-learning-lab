#![forbid(unsafe_code)]

use anyhow::Result;
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 5;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub enum Action {
    Up,
    Down,
    Left,
    Right,
    Stay,
}

impl Action {
    #[inline]
    pub fn from_index(i: usize) -> Action {
        match i {
            0 => Action::Up,
            1 => Action::Down,
            2 => Action::Left,
            3 => Action::Right,
            _ => Action::Stay,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvConfig {
    pub width: u32,
    pub height: u32,
    pub goal_zone_width: u32,
    pub max_steps: u32,

    pub shaping: bool,

    pub obstacles: bool,
    pub wall_density: f32,
    pub world_seed: u64,
}

impl EnvConfig {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.width >= 2, "width must be >= 2");
        anyhow::ensure!(self.height >= 2, "height must be >= 2");
        anyhow::ensure!(
            self.goal_zone_width >= 1 && self.goal_zone_width < self.width,
            "goal_zone_width must be in [1 .. width-1]"
        );
        anyhow::ensure!(self.max_steps >= 1, "max_steps must be >= 1");
        anyhow::ensure!(
            (0.0..=0.5).contains(&self.wall_density),
            "wall_density must be in [0.0 .. 0.5]"
        );
        Ok(())
    }

    #[inline]
    pub fn num_states(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    #[inline]
    pub fn is_goal_x(&self, x: u32) -> bool {
        x >= (self.width - self.goal_zone_width)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QLearnConfig {
    pub alpha: f32,
    pub gamma: f32,

    pub epsilon_start: f32,
    pub epsilon_end: f32,
    pub epsilon_decay_frac: f32,
}

impl QLearnConfig {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!((0.0..=1.0).contains(&self.alpha), "alpha must be in [0,1]");
        anyhow::ensure!((0.0..=1.0).contains(&self.gamma), "gamma must be in [0,1]");
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.epsilon_start),
            "epsilon_start must be in [0,1]"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.epsilon_end),
            "epsilon_end must be in [0,1]"
        );
        anyhow::ensure!(
            self.epsilon_end <= self.epsilon_start,
            "epsilon_end must be <= epsilon_start"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.epsilon_decay_frac),
            "epsilon_decay_frac must be in [0,1]"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderConfig {
    pub cell_px: u32,
    pub gif_delay_cs: u16,
}

impl RenderConfig {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.cell_px >= 1, "cell_px must be >= 1");
        anyhow::ensure!(self.gif_delay_cs >= 1, "gif_delay_cs must be >= 1");
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    pub env: EnvConfig,
    pub qlearn: QLearnConfig,
    pub render: RenderConfig,

    /// Seed used for training RNG (episode starts + exploration).
    pub train_seed: u64,
    /// Episodes used in training (stored for reproducibility).
    pub train_episodes: u32,
}

impl RunConfig {
    pub fn validate(&self) -> Result<()> {
        self.env.validate()?;
        self.qlearn.validate()?;
        self.render.validate()?;
        Ok(())
    }
}
