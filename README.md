# ONNX Runtime + CUDA + Axum REST API (с динамическим батчингом)

Высокопроизводительный сервер инференса на Rust с поддержкой GPU (CUDA), динамического батчинга и SIMD-препроцессинга (`zune-jpeg` + `fast_image_resize`).

## Что исправлено в v2
- Обновлена совместимость с `ort v2.0.0-rc.15` (`Tensor::from_array`, `try_extract_array`, новые пути модулей).
- Версия `ndarray` синхронизирована до `0.17`.
- Удален `.cargo/config.toml` с `target-cpu=native` во избежание ошибки `SIGILL` при компиляции билд-скриптов на виртуальных машинах и старых CPU (SIMD-инструкции определяются автоматически в рантайме).

## Запуск
1. Поместите файл модели `model.onnx` (с динамической первой осью батча) и словарь классов `labels.txt` в корень проекта.
2. Соберите проект в release-режиме:
   ```bash
   cargo build --release
   ```
3. Запустите сервер:
   ```bash
   cargo run --release --bin onnx-cuda-batching
   ```
4. Проверьте работу через `curl`:
   ```bash
   curl -X POST "http://127.0.0.1:8080/predict/raw" -H "Content-Type: application/octet-stream" --data-binary "@test.jpg"
   ```
5. Запустите нагрузочный тест (положив рядом `test.jpg`):
   ```bash
   cargo run --release --bin bench
   ```
