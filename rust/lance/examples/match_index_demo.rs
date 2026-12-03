// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which frame matched? Compares a multivector index that stores vector
//! positions with one that does not, on rows holding many vectors each.
//!
//! ROWS, VECTORS, DIM, QUERIES and DEMO_DIR override the defaults.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt32Type};
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch,
    RecordBatchIterator,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::builder::PQBuildParams;
use lance_linalg::distance::DistanceType;
use rand::{Rng, SeedableRng, rngs::StdRng};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    vectors: usize,
    dim: usize,
}

/// One row's vectors, reproducible from the row number.
fn row_vectors(row: usize, shape: &Shape) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(row as u64);
    (0..shape.vectors * shape.dim)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect()
}

fn batch(first: usize, count: usize, shape: &Shape) -> RecordBatch {
    let values: Vec<f32> = (first..first + count)
        .flat_map(|row| row_vectors(row, shape))
        .collect();
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), shape.dim as i32)
            .unwrap();
    let lists = ListArray::new(
        Arc::new(Field::new("item", vectors.data_type().clone(), true)),
        OffsetBuffer::from_lengths(std::iter::repeat_n(shape.vectors, count)),
        Arc::new(vectors),
        None,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("vector", lists.data_type().clone(), true),
    ]));
    let ids = Int32Array::from_iter_values(first as i32..(first + count) as i32);
    RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(lists)]).unwrap()
}

fn dir_bytes(path: &std::path::Path) -> u64 {
    std::fs::read_dir(path)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| match entry.metadata() {
                    Ok(meta) if meta.is_dir() => dir_bytes(&entry.path()),
                    Ok(meta) => meta.len(),
                    Err(_) => 0,
                })
                .sum()
        })
        .unwrap_or(0)
}

struct Run {
    elapsed: Duration,
    read_bytes: u64,
    read_iops: u64,
    /// Per query, the (row id, matched position) of each hit.
    hits: Vec<Vec<(i32, Option<u32>)>>,
}

async fn search(dataset: &Dataset, queries: &[Float32Array], match_index: bool) -> Run {
    let store = dataset.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let start = Instant::now();
    let mut hits = Vec::new();
    for query in queries {
        let mut scanner = dataset.scan();
        scanner
            .project(&["id"])
            .unwrap()
            .nearest("vector", query, 10)
            .unwrap()
            .nprobes(20);
        if match_index {
            scanner.with_match_index();
        }
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>();
        let matches = match_index.then(|| result["_match_index"].as_list::<i32>());
        hits.push(
            (0..result.num_rows())
                .map(|row| {
                    let position = matches.and_then(|matches| {
                        let row_matches = matches.value(row);
                        let row_matches = row_matches.as_primitive::<UInt32Type>();
                        row_matches.is_valid(0).then(|| row_matches.value(0))
                    });
                    (ids.value(row), position)
                })
                .collect(),
        );
    }
    let stats = store.io_stats_incremental();
    Run {
        elapsed: start.elapsed(),
        read_bytes: stats.read_bytes,
        read_iops: stats.read_iops,
        hits,
    }
}

fn report(label: &str, run: &Run, expected: Option<&[(i32, u32)]>) {
    let queries = run.hits.len() as f64;
    let found = expected.map(|expected| {
        run.hits
            .iter()
            .zip(expected)
            .filter(|(hits, (row, frame))| hits.contains(&(*row, Some(*frame))))
            .count()
    });
    println!(
        "{label:<34} {:>9.1} ms/query {:>10.2} MiB/query {:>7.1} reads/query{}",
        run.elapsed.as_secs_f64() * 1e3 / queries,
        run.read_bytes as f64 / queries / (1 << 20) as f64,
        run.read_iops as f64 / queries,
        found
            .map(|found| format!("   frame found {found}/{}", run.hits.len()))
            .unwrap_or_default(),
    );
}

#[tokio::main]
async fn main() {
    let shape = Shape {
        rows: env("ROWS", 200),
        vectors: env("VECTORS", 10_000),
        dim: env("DIM", 128),
    };
    let num_queries = env("QUERIES", 20);
    let dir = std::env::var("DEMO_DIR").unwrap_or_else(|_| "/tmp/match_index_demo".into());
    let uri = format!("{dir}/frames.lance");
    let _ = std::fs::remove_dir_all(&uri);

    let mut rng = StdRng::seed_from_u64(7);
    let per_batch = (64 << 20) / (shape.vectors * shape.dim * 4).max(1);
    let per_batch = per_batch.clamp(1, shape.rows);
    let schema = batch(0, 1, &shape).schema();
    let batches = (0..shape.rows)
        .step_by(per_batch)
        .map(move |first| Ok(batch(first, per_batch.min(shape.rows - first), &shape)));
    let params = WriteParams {
        max_rows_per_file: per_batch * 8,
        mode: WriteMode::Create,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches, schema),
        &uri,
        Some(params),
    )
    .await
    .unwrap();
    println!(
        "{} rows x {} vectors x {}-d, {:.2} GiB of vectors, {:.1} MiB per row",
        shape.rows,
        shape.vectors,
        shape.dim,
        (shape.rows * shape.vectors * shape.dim * 4) as f64 / (1u64 << 30) as f64,
        (shape.vectors * shape.dim * 4) as f64 / (1 << 20) as f64,
    );

    // Each query is one stored vector, slightly perturbed: the answer is known.
    let mut expected = Vec::new();
    let queries: Vec<Float32Array> = (0..num_queries)
        .map(|_| {
            let (row, frame) = (
                rng.random_range(0..shape.rows),
                rng.random_range(0..shape.vectors),
            );
            expected.push((row as i32, frame as u32));
            let vectors = row_vectors(row, &shape);
            Float32Array::from_iter_values(
                vectors[frame * shape.dim..(frame + 1) * shape.dim]
                    .iter()
                    .map(|value| value + rng.random_range(-0.01..0.01)),
            )
        })
        .collect();

    let partitions = (shape.rows * shape.vectors / 4096).max(16);
    for positions in [false, true] {
        let ivf = IvfBuildParams {
            element_index: positions,
            ..IvfBuildParams::new(partitions)
        };
        let params = VectorIndexParams::with_ivf_pq_params(
            DistanceType::Cosine,
            ivf,
            PQBuildParams::new(shape.dim / 8, 8),
        );
        let start = Instant::now();
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let built = start.elapsed();
        let index = &dataset.load_indices().await.unwrap()[0];
        let index_dir = std::path::Path::new(&uri)
            .join("_indices")
            .join(index.uuid.to_string());
        println!(
            "\nIVF_PQ, positions {}: built in {:.1} s, index {:.1} MiB",
            if positions { "stored" } else { "not stored" },
            built.as_secs_f64(),
            dir_bytes(&index_dir) as f64 / (1 << 20) as f64,
        );
        // Warm the index cache so both runs compare the search itself.
        search(&dataset, &queries, false).await;
        report(
            "  top-10 rows",
            &search(&dataset, &queries, false).await,
            None,
        );
        report(
            if positions {
                "  + matched position (index)"
            } else {
                "  + matched position (re-score)"
            },
            &search(&dataset, &queries, true).await,
            Some(&expected),
        );
    }
}
