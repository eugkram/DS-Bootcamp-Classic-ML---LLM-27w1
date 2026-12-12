# Ранжирование объявлений в поиске

## Как запустить решение

**Библиотеки:** Python 3.10+, `numpy`, `pandas`, `lightgbm`. Установка в виртуальное окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Данные:** в папку проекта после скачивания добавить `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`.

**Порядок запуска:**

```bash
python3 train.py        # обучает модель и сохраняет model.txt
python3 predict.py      # загружает model.txt и пишет submission.csv
python3 pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

Файл `features.py` с описанием метрики и признаков импортируют `train.py` и `predict.py`. Если данные лежат в другой папке, добавьте `--data-dir путь/к/данным` к `train.py` и `predict.py`.

**Файлы репозитория:**
- `.gitignore`
- `README.md` - этот файл
- `data_check1.py`, `data_check2.py` — проверка параметров на двух временных границах, проверка диапазона дней в train и test, перебор параметров и важность признаков
- `features.py` — признаки, метрика, загрузка данных.
- `make_baseline.py` — baseline по `pctr`
- `model.txt` — обученная модель. Создаётся `train.py`; если он есть, можно сразу запускать `predict.py`.
- `pack_submission.py` - упаковывает полный CSV прогнозов в компактный текст для Stepik.
- `predict.py` — прогноз на test, создаёт `submission.csv`.
- `submission-top10.txt` — ответ для stepik.
- `train.py` — обучение модели.

Метрика — средний NDCG@10 по выдачам с действием. Вклад объявления на позиции i равен `target / log₂(i + 1)`, позиции отсчитываются от единицы. В каждой выдаче сумму вкладов делят на сумму при идеальном порядке. При равном прогнозе выше оказывается объявление с лексикографически меньшим `item_id`.