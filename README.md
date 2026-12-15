# Mini-LLM

Компактний навчально-дослідницький проєкт — реалізація декодерної мовної моделі (Transformer) «з нуля» на PyTorch (без `AutoModel`) для порівняння різних архітектур за однакового бюджету токенів.

## Структура проєкту

* **`minillm/model.py`** — повна реалізація `GPT` (RoPE, GQA/MQA, RMSNorm, SwiGLU, sliding-window attention, weight tying, KV-кеш) та **Mixture-of-Experts (MoE)** (top-k роутер, Switch load-balance loss, router z-loss, `shared_expert`, гетерогенні експерти `hetero_experts`, cost-aware роутинг і динамічне пропускання експертів `skip_thresh` під час інференсу).
* **`minillm/baselines.py`** — базові моделі для порівняння: `Bigram` та одношарова `AttnLM` (лише self-attention без MLP і нормалізації).
* **`minillm/data.py`** — стрімінг корпусів (`tinystories`, `uk_wiki`), детерміноване розбиття по документах (90/5/5 train/val/test без витоку даних), навчання BPE-токенайзера лише на `train` і збереження у `uint16` `.bin`-файли.
* **`minillm/train.py`** — навчання будь-якої архітектури під фіксований бюджет токенів (`--tokens`), AdamW, warmup + cosine decay, опційний `bf16` на CPU, логування у `runs/<name>/log.jsonl` та збереження чекпоінта `ckpt.pt`.
* **`minillm/evaluate.py`** — оцінка на тестовому наборі (`loss`, `ppl`, `bpc`) та дві бінарні задачі: вибір правильного продовження тексту (Task A) і визначення речення зі збитим порядком слів (Task B).
* **`minillm/bench.py`** — профілювання інференсу: швидкість генерації з/без KV-кешу, FP32 / BF16 / динамічна квантизація INT8, `torch.compile`, розмір KV-кешу залежно від контексту та вплив порогу пропускання експертів у MoE.
* **`scripts/run_all.sh`** — запуск повної матриці експериментів (dense vs різні варіанти MoE на англійській та українській).
* **`scripts/sample.py`** — генерація тексту з навченого чекпоінта.
* **`scripts/make_report.py`** — агрегація `runs/*/result.json` у `reports/results.md` та побудова графіків навчання.

## Як запустити

Усі команди виконуються з кореня проєкту.

### 1. Підготовка даних (опційно, якщо `data/` ще не підготовлено)

```bash
python -m minillm.data --corpus tinystories --docs 20000 --vocab 2048
python -m minillm.data --corpus uk_wiki     --docs 20000 --vocab 4096
```

### 2. Навчання моделі

* **Dense GPT:**
  ```bash
  python -m minillm.train --name en_dense --data tinystories --tokens 10e6
  ```
* **MoE GPT:**
  ```bash
  python -m minillm.train --name en_moe --data tinystories --tokens 10e6 --moe 1 --n_experts 8 --top_k 2
  ```
* **Бейзлайни (`bigram` або `attn`):**
  ```bash
  python -m minillm.train --name bigram --kind bigram --lr 1e-2 --data tinystories --tokens 10e6
  ```

Корисні прапорці: `--batch 32`, `--block_size 128`, `--threads 4`, `--bf16 1`.

### 3. Оцінка на тестовому наборі

```bash
python -m minillm.evaluate --name en_dense
```

### 4. Генерація тексту (семплінг)

```bash
python scripts/sample.py --name en_dense --prompt "Once upon a time" --n 120 --temp 0.8
```

### 5. Профілювання інференсу

```bash
python -m minillm.bench --name en_dense --out reports/bench_en_dense.json
```

### 6. Повна матриця експериментів та звіт

* На Linux / Git Bash / WSL:
  ```bash
  bash scripts/run_all.sh
  ```
* Зведення результатів у `reports/results.md` та графіки:
  ```bash
  python scripts/make_report.py
  ```
