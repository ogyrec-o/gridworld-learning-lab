#![forbid(unsafe_code)]

use anyhow::{Context, Result};
use serde::Serialize;
use std::fs;
use std::io::BufWriter;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct MetricsRow {
    pub episode: u32,
    pub success: u8,
    pub steps: u32,
    pub epsilon: f32,
}

pub struct MetricsWriter {
    wtr: csv::Writer<BufWriter<fs::File>>,
}

impl MetricsWriter {
    pub fn new(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }

        let f = fs::File::create(path)
            .with_context(|| format!("failed to create {}", path.display()))?;
        let w = BufWriter::new(f);

        let wtr = csv::WriterBuilder::new().has_headers(true).from_writer(w);

        Ok(Self { wtr })
    }

    pub fn write(&mut self, row: MetricsRow) -> Result<()> {
        self.wtr
            .serialize(row)
            .context("failed to write metrics row")?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.wtr.flush().context("failed to flush metrics")?;
        Ok(())
    }
}
