use axum::{
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    routing::post,
    Json, Router,
};
use bytes::Bytes;
use fast_image_resize as fir;
use fast_image_resize::images::Image;
use ndarray::{Array4, Axis};
use ort::{
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};
use serde::Serialize;
use std::{fs, sync::Arc, time::Duration};
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};
use zune_jpeg::JpegDecoder;

const MAX_BATCH_SIZE: usize = 16;
const MAX_WAIT_MS: u64 = 10;
const TOP_K: usize = 5;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Serialize)]
struct ClassPrediction {
    class_id: usize,
    label: String,
    probability: f32,
}

#[derive(Serialize)]
struct PredictResponse {
    top_predictions: Vec<ClassPrediction>,
    batch_size_used: usize,
}

struct InferenceJob {
    tensor: Array4<f32>,
    reply_tx: oneshot::Sender<Result<(Vec<f32>, usize), String>>,
}

#[derive(Clone)]
struct AppState {
    job_tx: mpsc::Sender<InferenceJob>,
    labels: Arc<Vec<String>>,
}

fn load_labels(path: &str) -> Vec<String> {
    match fs::read_to_string(path) {
        Ok(content) => {
            let labels: Vec<String> = content
                .lines()
                .map(|line| line.trim().to_string())
                .filter(|line| !line.is_empty())
                .collect();
            info!("Загружено {} классов из {}", labels.len(), path);
            labels
        }
        Err(e) => {
            warn!(
                "Файл {} не найден ({}), будут возвращаться только индексы классов",
                path, e
            );
            vec![]
        }
    }
}

fn decode_to_rgb8(
    image_bytes: &[u8],
) -> Result<(Vec<u8>, u32, u32), Box<dyn std::error::Error + Send + Sync>> {
    if image_bytes.starts_with(&[0xFF, 0xD8]) {
        let mut decoder = JpegDecoder::new(image_bytes);
        let pixels = decoder
            .decode()
            .map_err(|e| format!("Ошибка zune-jpeg: {:?}", e))?;
        let info = decoder
            .info()
            .ok_or("Не удалось получить метаданные JPEG")?;

        if pixels.len() == (info.width as usize) * (info.height as usize) {
            let mut rgb_pixels = Vec::with_capacity(pixels.len() * 3);
            for &gray in &pixels {
                rgb_pixels.extend_from_slice(&[gray, gray, gray]);
            }
            return Ok((rgb_pixels, info.width as u32, info.height as u32));
        }

        Ok((pixels, info.width as u32, info.height as u32))
    } else {
        let dyn_img = image::load_from_memory(image_bytes)?;
        let rgb_img = dyn_img.to_rgb8();
        let (width, height) = rgb_img.dimensions();
        Ok((rgb_img.into_raw(), width, height))
    }
}

fn preprocess_image(
    image_bytes: &[u8],
) -> Result<Array4<f32>, Box<dyn std::error::Error + Send + Sync>> {
    let (raw_rgb, src_width, src_height) = decode_to_rgb8(image_bytes)?;
    let src_image = Image::from_vec_u8(src_width, src_height, raw_rgb, fir::PixelType::U8x3)?;

    let mut dst_image = Image::new(224, 224, fir::PixelType::U8x3);
    let mut resizer = fir::Resizer::new();
    resizer.resize(&src_image, &mut dst_image, None)?;

    let mut array = Array4::<f32>::zeros((1, 3, 224, 224));
    let dst_bytes = dst_image.buffer();
    let plane_size = 224 * 224;

    let inv_std = [
        1.0 / (255.0 * IMAGENET_STD[0]),
        1.0 / (255.0 * IMAGENET_STD[1]),
        1.0 / (255.0 * IMAGENET_STD[2]),
    ];
    let mean_scaled = [
        IMAGENET_MEAN[0] / IMAGENET_STD[0],
        IMAGENET_MEAN[1] / IMAGENET_STD[1],
        IMAGENET_MEAN[2] / IMAGENET_STD[2],
    ];

    if let Some(tensor_slice) = array.as_slice_mut() {
        let (r_plane, gb_planes) = tensor_slice.split_at_mut(plane_size);
        let (g_plane, b_plane) = gb_planes.split_at_mut(plane_size);

        for (i, rgb) in dst_bytes.chunks_exact(3).enumerate() {
            r_plane[i] = (rgb[0] as f32) * inv_std[0] - mean_scaled[0];
            g_plane[i] = (rgb[1] as f32) * inv_std[1] - mean_scaled[1];
            b_plane[i] = (rgb[2] as f32) * inv_std[2] - mean_scaled[2];
        }
    }

    Ok(array)
}

fn postprocess_logits(logits: &[f32], labels: &[String], top_k: usize) -> Vec<ClassPrediction> {
    if logits.is_empty() {
        return vec![];
    }

    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp_values: Vec<f32> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
    let sum_exp: f32 = exp_values.iter().sum();

    let mut indexed_probs: Vec<(usize, f32)> = exp_values
        .into_iter()
        .map(|e| e / sum_exp)
        .enumerate()
        .collect();

    indexed_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    indexed_probs
        .into_iter()
        .take(top_k)
        .map(|(class_id, probability)| {
            let label = labels
                .get(class_id)
                .cloned()
                .unwrap_or_else(|| format!("unknown_class_{}", class_id));
            ClassPrediction {
                class_id,
                label,
                probability,
            }
        })
        .collect()
}

async fn process_and_infer(
    state: &AppState,
    data: Bytes,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    if data.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Пустое тело запроса".into()));
    }

    let tensor = tokio::task::spawn_blocking(move || preprocess_image(&data))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("Некорректное изображение: {}", e)))?;

    let (reply_tx, reply_rx) = oneshot::channel();
    let job = InferenceJob { tensor, reply_tx };

    state
        .job_tx
        .send(job)
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Воркер недоступен".into()))?;

    let (raw_logits, batch_size_used) = reply_rx
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Воркер сбросил задачу".into()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let top_predictions = postprocess_logits(&raw_logits, &state.labels, TOP_K);

    Ok(Json(PredictResponse {
        top_predictions,
        batch_size_used,
    }))
}

async fn predict_raw_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    process_and_infer(&state, body).await
}

async fn predict_multipart_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("Ошибка чтения multipart: {}", e)))?
    {
        if field.name() == Some("file") {
            let data = field
                .bytes()
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("Ошибка чтения файла: {}", e)))?;
            return process_and_infer(&state, data).await;
        }
    }

    Err((
        StatusCode::BAD_REQUEST,
        "В форме отсутствует поле 'file'".into(),
    ))
}

async fn batch_worker(
    mut job_rx: mpsc::Receiver<InferenceJob>,
    mut session: Session,
    input_name: String,
    output_name: String,
) {
    let mut batch: Vec<InferenceJob> = Vec::with_capacity(MAX_BATCH_SIZE);

    loop {
        let first_job = match job_rx.recv().await {
            Some(job) => job,
            None => break,
        };
        batch.push(first_job);

        let deadline = tokio::time::Instant::now() + Duration::from_millis(MAX_WAIT_MS);
        while batch.len() < MAX_BATCH_SIZE {
            match tokio::time::timeout_at(deadline, job_rx.recv()).await {
                Ok(Some(job)) => batch.push(job),
                Ok(None) | Err(_) => break,
            }
        }

        let current_batch_size = batch.len();
        let views: Vec<_> = batch.iter().map(|j| j.tensor.view()).collect();
        let batched_tensor = match ndarray::concatenate(Axis(0), &views) {
            Ok(t) => t,
            Err(e) => {
                let err_msg = format!("Ошибка склейки батча: {}", e);
                for job in batch.drain(..) {
                    let _ = job.reply_tx.send(Err(err_msg.clone()));
                }
                continue;
            }
        };

        let input_value = match Tensor::from_array(batched_tensor) {
            Ok(t) => t,
            Err(e) => {
                let err_msg = format!("Ошибка создания ONNX-тензора: {}", e);
                for job in batch.drain(..) {
                    let _ = job.reply_tx.send(Err(err_msg.clone()));
                }
                continue;
            }
        };

        let inputs = ort::inputs![input_name.as_str() => input_value];

        match session.run(inputs) {
            Ok(outputs) => match outputs[output_name.as_str()].try_extract_array::<f32>() {
                Ok(output_array) => {
                    for (i, job) in batch.drain(..).enumerate() {
                        let row = output_array.index_axis(Axis(0), i);
                        let preds: Vec<f32> = row.iter().copied().collect();
                        let _ = job.reply_tx.send(Ok((preds, current_batch_size)));
                    }
                }
                Err(e) => {
                    let err_msg = format!("Ошибка извлечения выходного тензора: {}", e);
                    for job in batch.drain(..) {
                        let _ = job.reply_tx.send(Err(err_msg.clone()));
                    }
                }
            },
            Err(e) => {
                error!("Ошибка GPU инференса: {}", e);
                let err_msg = format!("Ошибка инференса: {}", e);
                for job in batch.drain(..) {
                    let _ = job.reply_tx.send(Err(err_msg.clone()));
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();

    let labels = load_labels("labels.txt");

    let env = ort::init().build()?;

    let session = Session::builder(&env)?
        .with_execution_providers([ep::CUDA::default().build()])?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .commit_from_file("model.onnx")?;

    let input_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());
    let output_name = session
        .outputs()
        .first()
        .map(|o| o.name().to_string())
        .unwrap_or_else(|| "output".to_string());

    info!(
        "Модель загружена (вход: '{}', выход: '{}')",
        input_name, output_name
    );

    let (job_tx, job_rx) = mpsc::channel::<InferenceJob>(1024);
    tokio::spawn(batch_worker(job_rx, session, input_name, output_name));

    let state = AppState {
        job_tx,
        labels: Arc::new(labels),
    };

    let app = Router::new()
        .route("/predict/raw", post(predict_raw_handler))
        .route("/predict/multipart", post(predict_multipart_handler))
        .layer(DefaultBodyLimit::max(10 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    info!("Сервер запущен на http://0.0.0.0:8080");
    axum::serve(listener, app).await?;

    Ok(())
}
