use bytes::Bytes;
use reqwest::Client;
use serde::Deserialize;
use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

const URL: &str = "http://127.0.0.1:8080/predict/raw";
const IMAGE_PATH: &str = "test.jpg";
const CONCURRENCY: usize = 32;
const TOTAL_REQUESTS: usize = 2000;

#[derive(Deserialize)]
struct BenchResponse {
    batch_size_used: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw_bytes = fs::read(IMAGE_PATH)
        .map_err(|e| format!("Не удалось прочитать {}: {}", IMAGE_PATH, e))?;
    let image_data = Bytes::from(raw_bytes);

    let client = Client::builder()
        .pool_max_idle_per_host(CONCURRENCY)
        .timeout(Duration::from_secs(10))
        .build()?;

    let completed = Arc::new(AtomicUsize::new(0));
    let errors = Arc::new(AtomicUsize::new(0));
    let latencies = Arc::new(Mutex::new(Vec::with_capacity(TOTAL_REQUESTS)));
    let batch_sizes = Arc::new(Mutex::new(Vec::with_capacity(TOTAL_REQUESTS)));

    println!(
        "Запуск нагрузочного теста: {} запросов, {} конкурентных потоков...",
        TOTAL_REQUESTS, CONCURRENCY
    );

    for _ in 0..20 {
        let _ = client.post(URL).body(image_data.clone()).send().await;
    }

    let start_time = Instant::now();
    let mut handles = Vec::with_capacity(CONCURRENCY);

    for _ in 0..CONCURRENCY {
        let client = client.clone();
        let data = image_data.clone();
        let completed = completed.clone();
        let errors = errors.clone();
        let latencies = latencies.clone();
        let batch_sizes = batch_sizes.clone();

        handles.push(tokio::spawn(async move {
            let mut local_latencies = Vec::new();
            let mut local_batches = Vec::new();

            loop {
                let current = completed.fetch_add(1, Ordering::Relaxed);
                if current >= TOTAL_REQUESTS {
                    break;
                }

                let req_start = Instant::now();
                let res = client
                    .post(URL)
                    .header("Content-Type", "application/octet-stream")
                    .body(data.clone())
                    .send()
                    .await;

                match res {
                    Ok(resp) if resp.status().is_success() => {
                        if let Ok(parsed) = resp.json::<BenchResponse>().await {
                            local_latencies.push(req_start.elapsed().as_secs_f64() * 1000.0);
                            local_batches.push(parsed.batch_size_used);
                        } else {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    _ => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            latencies.lock().await.extend(local_latencies);
            batch_sizes.lock().await.extend(local_batches);
        }));
    }

    for handle in handles {
        handle.await?;
    }

    let total_duration = start_time.elapsed();
    let mut all_latencies = latencies.lock().await;
    let all_batches = batch_sizes.lock().await;
    let err_count = errors.load(Ordering::Relaxed);

    if all_latencies.is_empty() {
        println!("Все запросы завершились с ошибкой! Проверьте, запущен ли сервер.");
        return Ok(());
    }

    all_latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let success_count = all_latencies.len();
    let rps = success_count as f64 / total_duration.as_secs_f64();

    let p50 = all_latencies[(success_count as f64 * 0.50) as usize];
    let p95 = all_latencies[(success_count as f64 * 0.95) as usize];
    let p99 = all_latencies[(success_count as f64 * 0.99).min((success_count - 1) as f64) as usize];
    let avg_latency: f64 = all_latencies.iter().sum::<f64>() / success_count as f64;
    let avg_batch: f64 = all_batches.iter().sum::<usize>() as f64 / success_count as f64;

    println!("\nРезультаты тестирования:");
    println!("-----------------------------------------");
    println!("Время теста:       {:.2} сек", total_duration.as_secs_f64());
    println!("Успешно / Ошибок:  {} / {}", success_count, err_count);
    println!("Throughput (RPS):  {:.2} req/sec", rps);
    println!("Средний батч:      {:.2} (макс. настроенный: 16)", avg_batch);
    println!("-----------------------------------------");
    println!("Задержка Avg:      {:.2} мс", avg_latency);
    println!("Задержка p50:      {:.2} мс", p50);
    println!("Задержка p95:      {:.2} мс", p95);
    println!("Задержка p99:      {:.2} мс", p99);
    println!("-----------------------------------------");

    Ok(())
}
