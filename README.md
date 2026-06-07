# Core Module Overview

## Scopo generale
La directory `core` contiene il cuore dell'applicazione: la logica di generazione delle immagini, la creazione dei pipeline e l'applicazione delle ottimizzazioni specifiche per l'hardware.

## Componenti principali

### `ai_image_generator.py`
- È il controller principale.
- Esegue l'inizializzazione rilevando l'hardware disponibile.
- Costruisce la configurazione di generazione.
- Crea il pipeline tramite `PipelineFactory`.
- Avvia la generazione di immagini singole o in batch.
- Gestisce il cleanup delle risorse.

### `components/config_manager.py`
- Gestisce le configurazioni di generazione e le impostazioni hardware.
- Definisce `GenerationConfig` e `OptimizationConfig`.
- Rileva il tipo di hardware (`rtx5060`, `high_vram`, `low_vram`, `cpu`).
- Restituisce la configurazione di ottimizzazione appropriata per l'hardware rilevato.
- Applica miglioramenti e pesature ai prompt.

### `components/model_loader.py`
- Carica i modelli e i pipeline diffusers.
- Separazione della logica di caricamento del modello dal resto del sistema.

### `components/pipeline_factory.py`
- Crea i pipeline per txt2img, img2img e inpainting.
- Configura lo scheduler scelto nella generazione.
- Applica le ottimizzazioni chiamando `apply_optimizations`.

### `components/optimization_strategy.py`
- Implementa le strategie di ottimizzazione hardware-specifiche.
- Definisce le strategie:
  - `RTX5060Optimization`
  - `HighVramOptimization`
  - `LowVramOptimization`
  - `DefaultOptimization`
- Seleziona una sola strategia in base al tipo di hardware rilevato.

## Flusso di esecuzione
1. `AIImageGenerator.initialize()` rileva l'hardware.
2. L'utente chiama un metodo di generazione (`generate_single_image`, `generate_batch_images`, `generate_img2img`).
3. Viene creato un `GenerationConfig` con i parametri richiesti.
4. `PipelineFactory` carica il modello e configura lo scheduler.
5. `apply_optimizations()` seleziona una strategia basata su `hardware_type`.
6. Il pipeline ottimizzato viene usato per generare l'immagine.
