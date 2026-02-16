#![forbid(unsafe_code)]

use crate::types::{Action, EnvConfig};
use anyhow::{Context, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use std::collections::VecDeque;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Pos {
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone)]
pub struct StepOutcome {
    pub next_state: u32,
    pub reward: f32,
    pub done: bool,
    pub success: bool,
}

#[derive(Debug, Clone)]
pub struct Gridworld {
    cfg: EnvConfig,
    walls: Vec<bool>,
    start_candidates: Vec<u32>,

    agent: Pos,
    steps: u32,
}

impl Gridworld {
    pub fn new(cfg: EnvConfig) -> Result<Self> {
        cfg.validate()?;

        let num_states = cfg.num_states();
        let (walls, start_candidates) = if cfg.obstacles {
            generate_walls_and_starts(&cfg)
                .context("failed to generate obstacle layout with reachable start/goal")?
        } else {
            let walls = vec![false; num_states];
            let starts = all_left_half_cells(&cfg, &walls);
            anyhow::ensure!(
                !starts.is_empty(),
                "no valid start candidates found (unexpected)"
            );
            (walls, starts)
        };

        let mut env = Self {
            cfg,
            walls,
            start_candidates,
            agent: Pos { x: 0, y: 0 },
            steps: 0,
        };

        // Put agent somewhere valid for initial state (not used in training; reset is called per episode).
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        env.reset(&mut rng)?;
        Ok(env)
    }

    pub fn reset<R: Rng>(&mut self, rng: &mut R) -> Result<u32> {
        self.steps = 0;

        anyhow::ensure!(
            !self.start_candidates.is_empty(),
            "no start candidates available"
        );
        let idx = rng.gen_range(0..self.start_candidates.len());
        let sid = self.start_candidates[idx];
        let (x, y) = self.pos_from_state_id(sid);
        self.agent = Pos { x, y };
        Ok(sid)
    }

    pub fn step(&mut self, action: Action) -> StepOutcome {
        let prev = self.agent;
        let mut next = prev;

        let (dx, dy) = match action {
            Action::Up => (0i32, -1i32),
            Action::Down => (0, 1),
            Action::Left => (-1, 0),
            Action::Right => (1, 0),
            Action::Stay => (0, 0),
        };

        let nx = prev.x as i32 + dx;
        let ny = prev.y as i32 + dy;

        if nx >= 0 && ny >= 0 && (nx as u32) < self.cfg.width && (ny as u32) < self.cfg.height {
            let candidate = Pos {
                x: nx as u32,
                y: ny as u32,
            };
            if !self.is_wall(candidate.x, candidate.y) {
                next = candidate;
            }
        }

        self.agent = next;
        self.steps = self.steps.saturating_add(1);

        let mut reward = -0.01_f32;

        if self.cfg.shaping {
            if next.x > prev.x {
                reward += 0.02;
            } else if next.x < prev.x {
                reward -= 0.02;
            }
        }

        let success = self.cfg.is_goal_x(next.x);
        if success {
            reward += 1.0;
        }

        let done = success || (self.steps >= self.cfg.max_steps);

        StepOutcome {
            next_state: self.state_id(next.x, next.y),
            reward,
            done,
            success,
        }
    }

    #[inline]
    pub fn agent_pos(&self) -> Pos {
        self.agent
    }

    #[inline]
    pub fn state_id(&self, x: u32, y: u32) -> u32 {
        // state_id = y*width + x
        (y * self.cfg.width) + x
    }

    #[inline]
    pub fn pos_from_state_id(&self, sid: u32) -> (u32, u32) {
        let w = self.cfg.width;
        let y = sid / w;
        let x = sid % w;
        (x, y)
    }

    #[inline]
    pub fn is_wall(&self, x: u32, y: u32) -> bool {
        let sid = self.state_id(x, y) as usize;
        self.walls.get(sid).copied().unwrap_or(false)
    }

    #[cfg(test)]
    pub(crate) fn set_agent_pos_for_test(&mut self, x: u32, y: u32) {
        self.agent = Pos { x, y };
        self.steps = 0;
    }
}

fn all_left_half_cells(cfg: &EnvConfig, walls: &[bool]) -> Vec<u32> {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let left_w = (cfg.width / 2) as usize;

    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..left_w {
            let sid = y * w + x;
            if !walls[sid] {
                out.push(sid as u32);
            }
        }
    }
    out
}

fn all_left_half_cells_reachable(cfg: &EnvConfig, walls: &[bool], reachable: &[bool]) -> Vec<u32> {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let left_w = (cfg.width / 2) as usize;

    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..left_w {
            let sid = y * w + x;
            if !walls[sid] && reachable[sid] {
                out.push(sid as u32);
            }
        }
    }
    out
}

fn generate_walls_and_starts(cfg: &EnvConfig) -> Result<(Vec<bool>, Vec<u32>)> {
    let num_states = cfg.num_states();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.world_seed ^ 0x00C0_FFEE_D00D_5EED_u64);

    for _attempt in 0..40 {
        let mut walls = vec![false; num_states];

        // Do not place walls inside the goal zone to keep demos/training stable.
        for y in 0..cfg.height {
            for x in 0..cfg.width {
                if cfg.is_goal_x(x) {
                    continue;
                }
                if rng.r#gen::<f32>() < cfg.wall_density {
                    let sid = (y * cfg.width + x) as usize;
                    walls[sid] = true;
                }
            }
        }

        let reachable = bfs_reachable_from_goal(cfg, &walls);
        let starts = all_left_half_cells_reachable(cfg, &walls, &reachable);

        if !starts.is_empty() {
            return Ok((walls, starts));
        }
    }

    anyhow::bail!("failed to sample a wall layout with at least one reachable start cell");
}

fn bfs_reachable_from_goal(cfg: &EnvConfig, walls: &[bool]) -> Vec<bool> {
    let w = cfg.width as usize;
    let h = cfg.height as usize;
    let mut vis = vec![false; w * h];
    let mut q = VecDeque::new();

    // Seed BFS with all goal-zone cells.
    let gx0 = (cfg.width - cfg.goal_zone_width) as usize;
    for y in 0..h {
        for x in gx0..w {
            let sid = y * w + x;
            if !walls[sid] && !vis[sid] {
                vis[sid] = true;
                q.push_back((x as i32, y as i32));
            }
        }
    }

    let dirs = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)];
    while let Some((cx, cy)) = q.pop_front() {
        for (dx, dy) in dirs {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                continue;
            }
            let sid = (ny as usize) * w + (nx as usize);
            if walls[sid] || vis[sid] {
                continue;
            }
            vis[sid] = true;
            q.push_back((nx, ny));
        }
    }

    vis
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Action;

    fn base_cfg(width: u32, height: u32) -> EnvConfig {
        EnvConfig {
            width,
            height,
            goal_zone_width: 2,
            max_steps: 10,
            shaping: false,
            obstacles: false,
            wall_density: 0.0,
            world_seed: 1,
        }
    }

    #[test]
    fn state_id_mapping_correctness() -> Result<()> {
        let cfg = base_cfg(4, 3);
        let env = Gridworld::new(cfg)?;
        let sid = env.state_id(2, 1);
        // y*width + x => 1*4 + 2 = 6
        assert_eq!(sid, 6);
        let (x, y) = env.pos_from_state_id(sid);
        assert_eq!((x, y), (2, 1));
        Ok(())
    }

    #[test]
    fn stepping_boundaries_cannot_exit_grid() -> Result<()> {
        let cfg = base_cfg(5, 5);
        let mut env = Gridworld::new(cfg)?;
        env.set_agent_pos_for_test(0, 0);

        let o1 = env.step(Action::Left);
        let (x1, y1) = env.pos_from_state_id(o1.next_state);
        assert_eq!((x1, y1), (0, 0));

        env.set_agent_pos_for_test(0, 0);
        let o2 = env.step(Action::Up);
        let (x2, y2) = env.pos_from_state_id(o2.next_state);
        assert_eq!((x2, y2), (0, 0));

        Ok(())
    }

    #[test]
    fn entering_goal_terminates_with_reward() -> Result<()> {
        let mut cfg = base_cfg(6, 4);
        cfg.goal_zone_width = 2; // goal x in [4,5]
        cfg.max_steps = 10;

        let mut env = Gridworld::new(cfg)?;
        env.set_agent_pos_for_test(3, 0);

        let out = env.step(Action::Right); // x=4 => goal
        assert!(out.done);
        assert!(out.success);
        // includes step penalty (-0.01) and terminal +1.0 => 0.99
        assert!((out.reward - 0.99).abs() < 1e-6);

        Ok(())
    }
}
