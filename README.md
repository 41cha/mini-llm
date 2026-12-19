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

## Швидка перевірка (Smoke-test)

Щоб швидко переконатися, що весь пайплайн працює без довгого навчання (на малому бюджеті `50e3` токенів):

```bash
python -m minillm.train --name test_dense --data tinystories --tokens 50e3 --batch 8 --block_size 64 --eval_every 20
python -m minillm.train --name test_moe   --data tinystories --tokens 50e3 --batch 8 --block_size 64 --eval_every 20 --moe 1 --n_experts 4 --top_k 2
python -m minillm.evaluate --name test_dense
python scripts/sample.py --name test_dense --prompt "Once upon a time" --n 40
python -m minillm.bench --name test_dense
```

Ознаки успішного проходження:
* `val` loss під час навчання стабільно зменшується (без `nan` / `inf`), у `runs/test_dense/` та `runs/test_moe/` створюються `ckpt.pt`, `log.jsonl`, `result.json`;
* `evaluate.py` виводить `test_loss`, `test_ppl`, `test_bpc` і точності на задачах;
* `sample.py` генерує текст без помилок;
* `bench.py` виводить швидкість декодування (`decode_tok_s`), `val_loss` у FP32/BF16/INT8 та розміри KV-кешу.

### Приклад отриманих результатів (`50e3` токенів)

* **Навчання (97 кроків):**
  * `test_dense` (`988,288` параметрів): `val` loss `7.632 → 4.909`, `ppl` `2062.5 → 135.5` (11 с)
  * `test_moe` (`1,518,720` всього / `990,336` активних): `val` loss `7.634 → 5.018`, `ppl` `2066.3 → 151.2` (13 с)
* **Оцінка (`test_dense`):**
  * `test_loss`: `4.90`, `test_ppl`: `134.13`, `test_bpc`: `1.969`
  * `task_continuation_acc`: `54.7%`, `task_wordorder_acc`: `89.3%`
* **Профілювання (`test_dense`):**
  * `decode_tok_s`: `234.5` (FP32 без кешу) → `371.4` (FP32 з KV-кешем), `351.6` (BF16), `136.2` (INT8)
  * `val_loss`: `4.948` (FP32 / BF16), `4.949` (INT8)

## Порівняння Dense та MoE, графіки та висновки

Зведена таблиця результатів та графіки навчання генеруються скриптом `scripts/make_report.py`:
* Таблиця результатів: [`reports/results.md`](reports/results.md)
* Графік кривих навчання: [`reports/curves_tinystories.png`](reports/curves_tinystories.png)

| run | data | params | active | val ppl | test ppl | test bpc | task A (cont.) | task B (order) | train s |
|---|---|---|---|---|---|---|---|---|---|
| bigram | tinystories | 4.19M | 4.19M | 54.53 | 53.02 | 1.596 | 0.55 | 0.99 | 114 |
| test_dense | tinystories | 0.99M | 0.99M | 135.55 | 134.13 | 1.969 | 0.55 | 0.89 | 11 |
| test_moe | tinystories | 1.52M | 0.99M | 151.16 | nan | nan | nan | nan | 13 |

![Криві навчання](reports/curves_tinystories.png)

### Повноцінне порівняння (рекомендований прогін на `2e6` токенів)

На `50k` токенів обидві моделі ще сильно недонавчені, тому для переконливого порівняння варто прогнати хоча б `2e6`–`6e6` токенів:

```bash
python -m minillm.train --name en_dense --data tinystories --tokens 2e6 --batch 32 --block_size 128 --threads 4 --eval_every 100
python -m minillm.train --name en_moe   --data tinystories --tokens 2e6 --batch 32 --block_size 128 --threads 4 --eval_every 100 --moe 1 --n_experts 8 --top_k 2
python -m minillm.evaluate --name en_dense
python -m minillm.evaluate --name en_moe
python scripts/make_report.py
```

### Висновки: яка архітектура краща та чому

* **За однакових активних параметрів і бюджету токенів (`active_params`):**
  * **MoE** має більшу загальну ємність (більше параметрів у експертах) при майже тій самій вартості одного forward-проходу (`active_params`), тому на достатньому обсязі даних (мільйони токенів) зазвичай досягає **нижчого `val_loss` / `ppl`**, ніж Dense-модель того ж розміру.
  * **Dense** простіша в оптимізації, не потребує балансування навантаження (`aux_loss`, `z_loss`) і на **дуже малих бюджетах** (як у smoke-тесті `50k` токенів: `ppl 135.5` проти `151.2`) сходиться швидше, бо всі параметри оновлюються на кожному батчі.
* **Коли що краще:**
  * **Dense** краще для малих моделей/датасетів, обмеженої пам'яті (менше ваг у RAM/VRAM) і простого інференсу.
  * **MoE** краще для масштабування якості без пропорційного зростання обчислень на токен, особливо якщо важлива якість при фіксованому FLOPs-бюджеті (або з `shared_expert` і `cost`-роутером для балансу швидкості та якості).

## Додаткове завдання: LoRA + 4-bit квантизація (`Qwen/Qwen3.5-0.8B`)

Ноутбук для Google Colab (T4 GPU): [`qwen_lora_4bit_uk.ipynb`](qwen_lora_4bit_uk.ipynb)  
Датасет: [`ukr-detect/ukr-emotions-intensity`](https://huggingface.co/datasets/ukr-detect/ukr-emotions-intensity) (класифікація емоцій українських текстів: `Joy`, `Fear`, `Anger`, `Sadness`, `Disgust`, `Surprise`).

### Опубліковані моделі на Hugging Face
* LoRA-адаптер: [`41cha/qwen3.5-0.8b-uk-emotions-lora`](https://huggingface.co/41cha/qwen3.5-0.8b-uk-emotions-lora)
* Квантизована 4-bit (NF4) модель: [`41cha/qwen3.5-0.8b-uk-emotions-4bit`](https://huggingface.co/41cha/qwen3.5-0.8b-uk-emotions-4bit)

![Опубліковані моделі на Hugging Face](reports/hf_models.jpg)

### Динаміка навчання LoRA (2 епохи)

| Step | Training Loss |
|---|---|
| 25 | 2.293722 |
| 50 | 1.490643 |
| 75 | 1.441974 |
| 100 | 1.414368 |
| 125 | 1.418885 |
| 150 | 1.418255 |
| 175 | 1.447618 |

![Таблиця Training Loss у Colab](reports/lora_training_loss.png)

### Порівняння моделей (якість, швидкість, розмір, VRAM)

| Етап | Accuracy | Швидкість (`tok/s`) | VRAM (`MB`) | Розмір на диску (`MB`) |
|---|---|---|---|---|
| Base (FP16) | 0.075 | 16.10 | 1480.0 | 1454.2 |
| LoRA (FP16) | 0.075 | 12.71 | 1484.1 | 23.2 (лише адаптер) |
| Merged 4-bit (NF4) | 0.000 | 12.67 | 783.4 | 750.2 |

**Висновки:**
* **4-бітна квантизація (NF4)** зменшила споживання **VRAM майже у 2×** (`1484 МБ → 783 МБ`) та розмір моделі на диску (`1454 МБ → 750 МБ`).
* **LoRA-адаптер** займає лише **23.2 МБ** (у ~63× менше за повну модель).
* Для підвищення `accuracy` на 0.8B моделі варто рахувати `loss` лише на токенах відповіді (completion-only) та збільшити кількість епох або `max_new_tokens`.

### Швидкий запуск моделей з Hugging Face

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "41cha/qwen3.5-0.8b-uk-emotions-4bit"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

prompt = (
    "Визнач емоцію тексту. Обери один варіант із: Joy, Fear, Anger, Sadness, Disgust, Surprise.\n\n"
    "Текст: Сьогодні чудовий день, я дуже радий!\n"
    "Відповідь:"
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```




