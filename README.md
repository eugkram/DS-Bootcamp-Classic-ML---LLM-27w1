# Ранжирование объявлений в поиске

## Как запустить решение

**Библиотеки:** Python 3.10+, `numpy`, `pandas`, `lightgbm`. Установка в виртуальное окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Данные:** положите в папку проекта `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`, `pack_submission.py`.

**Порядок запуска:**

```bash
python3 train.py        # обучает модель и сохраняет model.txt
python3 predict.py      # загружает model.txt и пишет submission.csv
python3 pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

Файл `features.py` с описанием метрики и признаков: его импортируют `train.py` и `predict.py`. Если данные лежат в другой папке, добавьте `--data-dir путь/к/данным` к `train.py` и `predict.py`.

**Файлы репозитория:**
- `features.py` — признаки, метрика, загрузка данных.
- `train.py` — обучение модели.
- `predict.py` — прогноз на test, создаёт `submission.csv`.
- `model.txt` — обученная модель. Создаётся `train.py`; если он есть, можно сразу запускать `predict.py`.
- `submission-top10.txt` — ответ для stepik.
- `make_baseline.py` — baseline по `pctr`
- `data_check1.py`, `data_check2.py` — проверка параметров на двух временных границах, проверка диапазона дней в train и test, перебор параметров и важность признаков

Метрика — средний NDCG@10 по выдачам с действием. Вклад объявления на позиции i равен `target / log₂(i + 1)`, позиции отсчитываются от единицы. В каждой выдаче сумму вкладов делят на сумму при идеальном порядке. При равном прогнозе выше оказывается объявление с лексикографически меньшим `item_id`.