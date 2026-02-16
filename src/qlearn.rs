#![forbid(unsafe_code)]

use crate::env::Gridworld;
use crate::metrics::{MetricsRow, MetricsWriter};
use crate::types::{Action, NUM_ACTIONS, RunConfig};
use anyhow::{Context, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QTableBin {
    pub width: u32,
    pub height: u32,
    pub num_actions: u32,
    pub q: Vec<f32>,
}

#[derive(Debug, Copy, Clone)]
pub struct Transition {
    pub reward: f32,
    pub next: u32,
    pub done: bool,
}

#[derive(Debug, Copy, Clone)]
pub struct LearnParams {
    pub alpha: f32,
    pub gamma: f32,
}

impl QTableBin {
    pub fn new(width: u32, height: u32) -> Self {
        let states = (width as usize) * (height as usize);
        let q = vec![0.0_f32; states * NUM_ACTIONS];
        Self {
            width,
            height,
            num_actions: NUM_ACTIONS as u32,
            q,
        }
    }

    #[inline]
    pub fn idx(&self, state: u32, action_idx: usize) -> usize {
        let s = state as usize;
        s * (self.num_actions as usize) + action_idx
    }

    #[inline]
    pub fn max_q(&self, state: u32) -> f32 {
        let base = (state as usize) * (self.num_actions as usize);
        let slice = &self.q[base..base + (self.num_actions as usize)];
        slice
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, |a, b| a.max(b))
    }

    #[inline]
    pub fn best_action_greedy(&self, state: u32) -> usize {
        let base = (state as usize) * (self.num_actions as usize);
        let slice = &self.q[base..base + (self.num_actions as usize)];

        let mut best_i = 0usize;
        let mut best_v = slice[0];
        for (i, &v) in slice.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    pub fn select_action_eps_greedy<R: Rng>(&self, state: u32, eps: f32, rng: &mut R) -> usize {
        let p: f32 = rng.r#gen();
        if p < eps {
            rng.gen_range(0..(self.num_actions as usize))
        } else {
            // Random tie-break among max actions for better exploration (deterministic given RNG).
            let base = (state as usize) * (self.num_actions as usize);
            let slice = &self.q[base..base + (self.num_actions as usize)];
            let mut best = f32::NEG_INFINITY;
            for &v in slice {
                best = best.max(v);
            }
            let mut candidates = [0usize; NUM_ACTIONS];
            let mut n = 0usize;
            for (i, &v) in slice.iter().enumerate() {
                if (v - best).abs() < 1e-12 {
                    candidates[n] = i;
                    n += 1;
                }
            }
            if n <= 1 {
                candidates[0]
            } else {
                let pick = rng.gen_range(0..n);
                candidates[pick]
            }
        }
    }

    pub fn update(&mut self, state: u32, action_idx: usize, t: Transition, p: LearnParams) {
        let i = self.idx(state, action_idx);
        let q_sa = self.q[i];

        let target = if t.done {
            t.reward
        } else {
            t.reward + p.gamma * self.max_q(t.next)
        };

        self.q[i] = q_sa + p.alpha * (target - q_sa);
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }

        let f = fs::File::create(path)
            .with_context(|| format!("failed to create {}", path.display()))?;
        let mut w = BufWriter::new(f);
        bincode::serialize_into(&mut w, self).context("bincode serialize failed")?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let f =
            fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mut r = BufReader::new(f);
        let q: QTableBin =
            bincode::deserialize_from(&mut r).context("bincode deserialize failed")?;
        Ok(q)
    }
}

#[derive(Debug)]
pub struct Trainer {
    cfg: RunConfig,
    q: QTableBin,
}

impl Trainer {
    pub fn new(cfg: RunConfig) -> Result<Self> {
        cfg.validate()?;
        let q = QTableBin::new(cfg.env.width, cfg.env.height);
        Ok(Self { cfg, q })
    }

    pub fn train(mut self, out_dir: &Path, log_every: u32, window: usize) -> Result<()> {
        fs::create_dir_all(out_dir)
            .with_context(|| format!("failed to create {}", out_dir.display()))?;

        let metrics_path = out_dir.join("metrics.csv");
        let mut metrics = MetricsWriter::new(&metrics_path)?;

        let mut env = Gridworld::new(self.cfg.env.clone())?;

        let mut rng = ChaCha8Rng::seed_from_u64(self.cfg.train_seed);

        let mut recent_success: VecDeque<u8> = VecDeque::with_capacity(window);
        let mut recent_steps_success: VecDeque<u32> = VecDeque::with_capacity(window);

        let episodes = self.cfg.train_episodes.max(1);

        println!("Training:");
        println!(
            "  grid={}x{}, goal_zone_width={}, max_steps={}",
            self.cfg.env.width,
            self.cfg.env.height,
            self.cfg.env.goal_zone_width,
            self.cfg.env.max_steps
        );
        println!(
            "  episodes={}, seed={}, obstacles={}, shaping={}",
            episodes, self.cfg.train_seed, self.cfg.env.obstacles, self.cfg.env.shaping
        );
        println!(
            "  alpha={:.3}, gamma={:.3}, epsilon: {:.2} -> {:.2} (linear over first {:.0}%)",
            self.cfg.qlearn.alpha,
            self.cfg.qlearn.gamma,
            self.cfg.qlearn.epsilon_start,
            self.cfg.qlearn.epsilon_end,
            self.cfg.qlearn.epsilon_decay_frac * 100.0
        );
        println!();

        let learn = LearnParams {
            alpha: self.cfg.qlearn.alpha,
            gamma: self.cfg.qlearn.gamma,
        };

        for ep in 1..=episodes {
            let eps = epsilon_for_episode(
                ep,
                episodes,
                self.cfg.qlearn.epsilon_start,
                self.cfg.qlearn.epsilon_end,
                self.cfg.qlearn.epsilon_decay_frac,
            );

            let mut state = env.reset(&mut rng)?;
            let mut steps_taken = 0u32;
            let mut success = 0u8;

            for _ in 0..self.cfg.env.max_steps {
                let a_idx = self.q.select_action_eps_greedy(state, eps, &mut rng);
                let action = Action::from_index(a_idx);

                let out = env.step(action);
                self.q.update(
                    state,
                    a_idx,
                    Transition {
                        reward: out.reward,
                        next: out.next_state,
                        done: out.done,
                    },
                    learn,
                );

                state = out.next_state;
                steps_taken += 1;

                if out.done {
                    success = if out.success { 1 } else { 0 };
                    break;
                }
            }

            metrics.write(MetricsRow {
                episode: ep,
                success,
                steps: steps_taken,
                epsilon: eps,
            })?;

            push_window_u8(&mut recent_success, window, success);
            if success == 1 {
                push_window_u32(&mut recent_steps_success, window, steps_taken);
            }

            if log_every > 0 && (ep % log_every == 0 || ep == 1) {
                let succ_rate = if recent_success.is_empty() {
                    0.0
                } else {
                    let sum: u32 = recent_success.iter().map(|&v| v as u32).sum();
                    (sum as f32) / (recent_success.len() as f32)
                };

                let avg_steps = if recent_steps_success.is_empty() {
                    None
                } else {
                    let sum: u32 = recent_steps_success.iter().copied().sum();
                    Some((sum as f32) / (recent_steps_success.len() as f32))
                };

                match avg_steps {
                    Some(s) => {
                        println!(
                            "ep {:>5}/{:<5}  success_rate(last {:>3})={:>6.2}%  avg_steps_to_success={:>6.1}  eps={:.3}",
                            ep,
                            episodes,
                            recent_success.len(),
                            succ_rate * 100.0,
                            s,
                            eps
                        );
                    }
                    None => {
                        println!(
                            "ep {:>5}/{:<5}  success_rate(last {:>3})={:>6.2}%  avg_steps_to_success=  n/a   eps={:.3}",
                            ep,
                            episodes,
                            recent_success.len(),
                            succ_rate * 100.0,
                            eps
                        );
                    }
                }
            }
        }

        metrics.flush()?;

        // Save artifacts.
        let q_path = out_dir.join("qtable.bin");
        self.q.save(&q_path)?;

        let cfg_path = out_dir.join("config.json");
        save_json(&cfg_path, &self.cfg)?;

        Ok(())
    }
}

fn epsilon_for_episode(ep: u32, total: u32, start: f32, end: f32, decay_frac: f32) -> f32 {
    if total <= 1 {
        return end;
    }
    let decay_episodes = ((total as f32) * decay_frac).round().max(1.0) as u32;

    if ep >= decay_episodes {
        end
    } else {
        let t = (ep as f32) / (decay_episodes as f32);
        (start + t * (end - start)).clamp(end, start)
    }
}

fn push_window_u8(buf: &mut VecDeque<u8>, cap: usize, v: u8) {
    if cap == 0 {
        return;
    }
    if buf.len() == cap {
        buf.pop_front();
    }
    buf.push_back(v);
}

fn push_window_u32(buf: &mut VecDeque<u32>, cap: usize, v: u32) {
    if cap == 0 {
        return;
    }
    if buf.len() == cap {
        buf.pop_front();
    }
    buf.push_back(v);
}

fn save_json(path: &Path, cfg: &RunConfig) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(cfg).context("failed to serialize config json")?;
    fs::write(path, bytes).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_update_changes_value_and_no_panic() {
        let mut q = QTableBin::new(2, 2);
        let s = 0u32;
        let a = 3usize;
        let ns = 1u32;

        assert_eq!(q.q[q.idx(s, a)], 0.0);
        q.update(
            s,
            a,
            Transition {
                reward: 1.0,
                next: ns,
                done: true,
            },
            LearnParams {
                alpha: 0.5,
                gamma: 0.0,
            },
        );
        assert!((q.q[q.idx(s, a)] - 0.5).abs() < 1e-6);
    }
}
