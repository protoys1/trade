import os
import gc
import sys
import time
import zipfile
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete, hf_hub_download

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# --- КОНФИГУРАЦИЯ ---
SYMBOL = os.getenv("SYMBOL", "ADAUSDT").upper()
DAYS_BACK = int(os.getenv("DAYS_BACK", 15))  # Глубина проверки закрытых дней
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 5))

HF_TOKEN = os.getenv("HF_TOKEN")
HF_REPO_ID = os.getenv("HF_REPO_ID", "movielogline/trade")

METRICS_NUMERIC_COLS = [
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ НАДЁЖНОСТИ (РЕТРАИ, ПОТОКОВОЕ СКАЧИВАНИЕ, ПАРСИНГ)
# =============================================================================
def _parse_bool_series(s: pd.Series) -> pd.Series:
    """Безопасно переводит bool / 'true' / 'false' / 1 / 0 в чистый bool без искажения строки 'false'."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t"])


def _download_zip_to_temp(url: str, tmp_zip_path: str, timeout: int = 180) -> int:
    """Скачивает ZIP поточно на диск (не забивает RAM) с экспоненциальными ретраями."""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code == 404:
                    return 404
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                if resp.status_code != 200:
                    return resp.status_code

                with open(tmp_zip_path, "wb") as f_out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f_out.write(chunk)
                return 200
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait_s = min(60, 4 * (2 ** (attempt - 1)))
                print(f"  [Retry {attempt}/{MAX_RETRIES}] Сбой скачивания ({e}), повтор через {wait_s}с...")
                time.sleep(wait_s)
    raise RuntimeError(f"Не удалось скачать {url} после {MAX_RETRIES} попыток: {last_err}")


def _list_repo_files_with_retry(api: HfApi) -> set[str]:
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return set(api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset"))
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait_s = min(60, 4 * (2 ** (attempt - 1)))
                print(f"  [HF List Retry {attempt}/{MAX_RETRIES}] {str(e)[:140]} -> пауза {wait_s}с...")
                time.sleep(wait_s)
    raise RuntimeError(f"Не удалось получить список файлов HF: {last_err}")


def _hf_download_with_retry(repo_file: str) -> str:
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                filename=repo_file,
                token=HF_TOKEN,
            )
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait_s = min(45, 3 * (2 ** (attempt - 1)))
                print(f"  [HF Download Retry {attempt}/{MAX_RETRIES}] {repo_file}: {str(e)[:120]} -> пауза {wait_s}с...")
                time.sleep(wait_s)
    raise last_err


def _hf_commit_with_retry(api: HfApi, operations: list, commit_message: str, repo_files: set[str] | None = None):
    """Безопасный коммит в HF с ретраями на 429/5xx/таймаутах и очисткой устаревших удалений."""
    ops = list(operations)
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        if not ops:
            return None
        try:
            res = api.create_commit(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=commit_message,
            )
            if repo_files is not None:
                for op in ops:
                    if isinstance(op, CommitOperationAdd):
                        repo_files.add(op.path_in_repo)
                    elif isinstance(op, CommitOperationDelete):
                        repo_files.discard(op.path_in_repo)
            return res
        except Exception as e:
            last_err = e
            err_low = str(e).lower()
            # Если файл из списка на удаление уже удалён параллельным процессом — перечитываем репозиторий
            if ("does not exist" in err_low or "not found" in err_low) and any(isinstance(o, CommitOperationDelete) for o in ops):
                try:
                    fresh = _list_repo_files_with_retry(api)
                    if repo_files is not None:
                        repo_files.clear()
                        repo_files.update(fresh)
                    ops = [
                        o for o in ops
                        if not isinstance(o, CommitOperationDelete) or o.path_in_repo in fresh
                    ]
                except Exception:
                    pass

            if attempt < MAX_RETRIES:
                wait_s = min(90, 5 * (2 ** (attempt - 1)))
                print(f"  [HF Commit Retry {attempt}/{MAX_RETRIES}] {str(e)[:160]} -> пауза {wait_s}с...")
                time.sleep(wait_s)
    raise last_err


def _read_binance_trades_csv_from_zip(tmp_zip_path: str, expected_cols: list[str]) -> pd.DataFrame:
    """Читает CSV из ZIP, автоматически распознавая наличие или отсутствие заголовка (Spot без шапки, Futures с шапкой)."""
    with zipfile.ZipFile(tmp_zip_path, "r") as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f_peek:
            first_line = f_peek.readline().decode("utf-8", errors="ignore").strip()

        if not first_line:
            return pd.DataFrame()

        # Если первый символ не цифра — значит первая строка это текстовый заголовок (id,price,qty,...)
        has_header = not first_line[0].isdigit()

        with z.open(csv_name) as f:
            if has_header:
                df = pd.read_csv(f, header=0, low_memory=False)
                rename_map = {"id": "trade_id", "isBuyerMaker": "is_buyer_maker", "isBestMatch": "is_best_match", "quoteQty": "quote_qty"}
                df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
            else:
                df = pd.read_csv(f, header=None, names=expected_cols, low_memory=False)

    return df


# =============================================================================
# 1. СПОТОВЫЕ ТИКИ (СДЕЛКИ)
# =============================================================================
def download_and_convert_spot_day(symbol: str, date_str: str) -> str | None:
    """Скачивает официальный суточный ZIP спотовых сделок с Binance Vision."""
    url = f"https://data.binance.vision/data/spot/daily/trades/{symbol}/{symbol}-trades-{date_str}.zip"
    print(f"[Spot {date_str}] Запрос официального архива: {url}")
    tmp_zip = f"tmp_{symbol}_{date_str}_spot.zip"

    try:
        code = _download_zip_to_temp(url, tmp_zip, timeout=180)
        if code != 200:
            print(f"[Spot {date_str}] Официальный архив пока недоступен (HTTP {code}).")
            return None

        cols = ["trade_id", "price", "qty", "quote_qty", "time", "is_buyer_maker", "is_best_match"]
        df = _read_binance_trades_csv_from_zip(tmp_zip, cols)
        if df.empty:
            return None

        for num_c in ("trade_id", "time"):
            df[num_c] = pd.to_numeric(df[num_c], errors="coerce")
        for flt_c in ("price", "qty", "quote_qty"):
            df[flt_c] = pd.to_numeric(df[flt_c], errors="coerce")
        df = df.dropna(subset=["trade_id", "price", "qty", "time"]).copy()
        if df.empty:
            return None

        df["trade_id"] = df["trade_id"].astype("int64")
        df["price"] = df["price"].astype("float64")
        df["qty"] = df["qty"].astype("float64")
        df["quote_qty"] = df["quote_qty"].astype("float64")
        df["time"] = df["time"].astype("int64")
        df["is_buyer_maker"] = _parse_bool_series(df["is_buyer_maker"])
        if "is_best_match" in df.columns:
            df["is_best_match"] = _parse_bool_series(df["is_best_match"])
        else:
            df["is_best_match"] = True

        sample_time = int(df["time"].iloc[0])
        unit = "us" if sample_time > 10**15 else "ms"
        df["timestamp"] = pd.to_datetime(df["time"], unit=unit, utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        tmp_path = f"tmp_{symbol}_{date_str}_spot_vision.parquet"
        df.to_parquet(tmp_path, compression="snappy", index=False)
        n_rows = len(df)
        del df
        gc.collect()
        print(f"[Spot {date_str}] Официальный архив сконвертирован: {n_rows:,} сделок")
        return tmp_path
    except Exception as e:
        print(f"[Spot {date_str} !] Ошибка при скачивании: {e}")
        return None
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)


def merge_existing_chunks_fallback(symbol: str, date_str: str, chunk_files: list[str]) -> str | None:
    """Fallback: склеивает потоковые чанки из репозитория в один full.parquet."""
    print(f"[Spot {date_str}] Fallback-склейка {len(chunk_files)} мелких чанков из HF...")
    dfs = []
    for repo_file in sorted(chunk_files):
        try:
            local_p = _hf_download_with_retry(repo_file)
            part_df = pd.read_parquet(local_p)
            if not part_df.empty:
                dfs.append(part_df)
        except Exception as e:
            print(f"  [!] Ошибка чтения чанка {repo_file}: {e}")

    if not dfs:
        return None

    full_df = pd.concat(dfs, ignore_index=True)
    del dfs
    if "time" in full_df.columns:
        full_df["time"] = pd.to_numeric(full_df["time"], errors="coerce")
        full_df = full_df.dropna(subset=["time"])
        full_df["time"] = full_df["time"].astype("int64")
        # Приводим к единой шкале, если попались смешанные ms и us
        if (full_df["time"] <= 10**15).any() and (full_df["time"] > 10**15).any():
            full_df.loc[full_df["time"] <= 10**15, "time"] *= 1000
    if "is_buyer_maker" in full_df.columns:
        full_df["is_buyer_maker"] = _parse_bool_series(full_df["is_buyer_maker"])
    if "is_best_match" in full_df.columns:
        full_df["is_best_match"] = _parse_bool_series(full_df["is_best_match"])

    if "trade_id" in full_df.columns:
        full_df = full_df.drop_duplicates(subset=["trade_id"]).sort_values("time")
    else:
        full_df = full_df.sort_values("time")

    tmp_path = f"tmp_{symbol}_{date_str}_spot_merged.parquet"
    full_df.to_parquet(tmp_path, compression="snappy", index=False)
    n_rows = len(full_df)
    del full_df
    gc.collect()
    print(f"[Spot {date_str} ✓] Склеено: {n_rows:,} уникальных тиков")
    return tmp_path


def sync_spot_closed_days(api: HfApi, repo_files: set[str], now_utc: datetime):
    """Синхронизирует спотовые тики: удаляет чанки и оставляет строго full.parquet."""
    print(f"\n--- 1. Архивация спотовых тиков ({SYMBOL}) ---")
    for days_ago in range(1, DAYS_BACK + 1):
        date_str = (now_utc - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        day_prefix = f"ticks/{SYMBOL}/{date_str}/"
        full_repo_path = f"{day_prefix}full.parquet"

        existing_in_day = [f for f in repo_files if f.startswith(day_prefix)]
        stray_chunks = [f for f in existing_in_day if f != full_repo_path]

        # Если full.parquet уже есть
        if full_repo_path in repo_files:
            if not stray_chunks:
                print(f"[Spot {date_str}] Чисто (только full.parquet). Пропуск.")
                continue

            print(f"[Spot {date_str}] Удаление {len(stray_chunks)} лишних чанков...")
            ops = [CommitOperationDelete(path_in_repo=f) for f in stray_chunks]
            try:
                _hf_commit_with_retry(
                    api,
                    ops,
                    f"Cleanup stray chunks for {SYMBOL} {date_str}",
                    repo_files=repo_files,
                )
            except Exception as e:
                print(f"[Spot {date_str} !] Ошибка очистки чанков: {e}")
            continue

        # full.parquet ещё нет — пробуем Binance Vision, при неудаче склеиваем накопленные чанки
        tmp_parquet = download_and_convert_spot_day(SYMBOL, date_str)
        if not tmp_parquet and stray_chunks:
            tmp_parquet = merge_existing_chunks_fallback(SYMBOL, date_str, stray_chunks)

        if not tmp_parquet:
            print(f"[Spot {date_str} -] Нет данных ни на Binance, ни в репозитории. Пропуск.")
            continue

        try:
            operations = []
            if stray_chunks:
                print(f"[Spot {date_str}] Замена {len(stray_chunks)} чанков на full.parquet...")
                for old_f in stray_chunks:
                    operations.append(CommitOperationDelete(path_in_repo=old_f))

            operations.append(CommitOperationAdd(path_in_repo=full_repo_path, path_or_fileobj=tmp_parquet))
            _hf_commit_with_retry(
                api,
                operations,
                f"Archive full day {SYMBOL} {date_str} (replace chunks with full.parquet)",
                repo_files=repo_files,
            )
            print(f"[Spot {date_str} ✓] Заархивировано в {full_repo_path}")
        except Exception as e:
            print(f"[Spot {date_str} !] Ошибка коммита: {e}")
        finally:
            if os.path.exists(tmp_parquet):
                os.remove(tmp_parquet)
            gc.collect()


# =============================================================================
# 2. ФЬЮЧЕРСНЫЕ ТИКИ (СДЕЛКИ И ЛИКВИДАЦИИ USDT-M)
# =============================================================================
def download_and_convert_futures_trades_day(symbol: str, date_str: str) -> str | None:
    """Скачивает суточный архив фьючерсных сделок (USDT-M Futures trades) с Binance Vision."""
    url = f"https://data.binance.vision/data/futures/um/daily/trades/{symbol}/{symbol}-trades-{date_str}.zip"
    print(f"[Futures Trades {date_str}] Запрос архива сделок: {url}")
    tmp_zip = f"tmp_{symbol}_{date_str}_fut.zip"

    try:
        code = _download_zip_to_temp(url, tmp_zip, timeout=180)
        if code != 200:
            print(f"[Futures Trades {date_str}] Архив пока недоступен на Binance (HTTP {code}).")
            return None

        # На фьючерсах Binance в CSV есть заголовок id,price,qty,quote_qty,time,is_buyer_maker
        cols = ["trade_id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]
        df = _read_binance_trades_csv_from_zip(tmp_zip, cols)
        if df.empty:
            return None

        for num_c in ("trade_id", "time"):
            df[num_c] = pd.to_numeric(df[num_c], errors="coerce")
        for flt_c in ("price", "qty", "quote_qty"):
            df[flt_c] = pd.to_numeric(df[flt_c], errors="coerce")
        df = df.dropna(subset=["trade_id", "price", "qty", "time"]).copy()
        if df.empty:
            return None

        df["trade_id"] = df["trade_id"].astype("int64")
        df["price"] = df["price"].astype("float64")
        df["qty"] = df["qty"].astype("float64")
        df["quote_qty"] = df["quote_qty"].astype("float64")
        df["time"] = df["time"].astype("int64")
        df["is_buyer_maker"] = _parse_bool_series(df["is_buyer_maker"])

        sample_time = int(df["time"].iloc[0])
        unit = "us" if sample_time > 10**15 else "ms"
        df["timestamp"] = pd.to_datetime(df["time"], unit=unit, utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        tmp_path = f"tmp_{symbol}_{date_str}_futures_trades.parquet"
        df.to_parquet(tmp_path, compression="snappy", index=False)
        n_rows = len(df)
        del df
        gc.collect()
        print(f"[Futures Trades {date_str}] Сконвертировано фьючерсных сделок: {n_rows:,}")
        return tmp_path
    except Exception as e:
        print(f"[Futures Trades {date_str} !] Ошибка: {e}")
        return None
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)


def sync_futures_trades_days(api: HfApi, repo_files: set[str], now_utc: datetime):
    """Синхронизирует тики фьючерсных сделок (USDT-M)."""
    print(f"\n--- 2. Архивация фьючерсных сделок/тиков ({SYMBOL}) ---")
    for days_ago in range(1, DAYS_BACK + 1):
        date_str = (now_utc - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        day_prefix = f"futures_ticks/{SYMBOL}/{date_str}/"
        repo_path = f"{day_prefix}full.parquet"
        stray_chunks = [f for f in repo_files if f.startswith(day_prefix) and f != repo_path]

        if repo_path in repo_files:
            if not stray_chunks:
                print(f"[Futures Trades {date_str}] Уже заархивирован. Пропуск.")
                continue
            print(f"[Futures Trades {date_str}] Очистка {len(stray_chunks)} лишних чанков...")
            ops = [CommitOperationDelete(path_in_repo=f) for f in stray_chunks]
            try:
                _hf_commit_with_retry(api, ops, f"Cleanup futures chunks {SYMBOL} {date_str}", repo_files=repo_files)
            except Exception as e:
                print(f"[Futures Trades {date_str} !] Ошибка очистки: {e}")
            continue

        tmp_parquet = download_and_convert_futures_trades_day(SYMBOL, date_str)
        if not tmp_parquet:
            continue

        try:
            operations = [CommitOperationDelete(path_in_repo=f) for f in stray_chunks]
            operations.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=tmp_parquet))
            _hf_commit_with_retry(
                api,
                operations,
                f"Archive full day futures trades {SYMBOL} {date_str}",
                repo_files=repo_files,
            )
            print(f"[Futures Trades {date_str} ✓] Загружено в {repo_path}")
        except Exception as e:
            print(f"[Futures Trades {date_str} !] Ошибка коммита: {e}")
        finally:
            if os.path.exists(tmp_parquet):
                os.remove(tmp_parquet)
            gc.collect()


# =============================================================================
# 3. ФЬЮЧЕРСНЫЕ МЕТРИКИ (OI + L/S RATIO)
# =============================================================================
def download_and_convert_metrics_day(symbol: str, date_str: str) -> str | None:
    """Скачивает суточный архив 5m метрик фьючерсов (OI, L/S) с Binance Vision."""
    url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{date_str}.zip"
    print(f"[Metrics {date_str}] Запрос архива метрик: {url}")
    tmp_zip = f"tmp_{symbol}_{date_str}_metrics.zip"

    try:
        code = _download_zip_to_temp(url, tmp_zip, timeout=90)
        if code != 200:
            print(f"[Metrics {date_str}] Архив пока недоступен на Binance (HTTP {code}).")
            return None

        with zipfile.ZipFile(tmp_zip, "r") as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                df = pd.read_csv(f)

        if df.empty:
            return None

        df.columns = [c.strip() for c in df.columns]
        for col in METRICS_NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["timestamp"] = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        tmp_path = f"tmp_{symbol}_{date_str}_metrics_full.parquet"
        df.to_parquet(tmp_path, compression="snappy", index=False)
        n_rows = len(df)
        del df
        gc.collect()
        print(f"[Metrics {date_str}] Сконвертировано 5m срезов: {n_rows:,}")
        return tmp_path
    except Exception as e:
        print(f"[Metrics {date_str} !] Ошибка: {e}")
        return None
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)


def sync_futures_metrics_days(api: HfApi, repo_files: set[str], now_utc: datetime):
    """Синхронизирует фьючерсные метрики (OI + Long/Short Ratio)."""
    print(f"\n--- 3. Архивация фьючерсных метрик OI + L/S ({SYMBOL}) ---")
    operations = []
    temp_files = []

    try:
        for days_ago in range(1, DAYS_BACK + 1):
            date_str = (now_utc - timedelta(days=days_ago)).strftime("%Y-%m-%d")
            repo_path = f"metrics/{SYMBOL}/{date_str}/full.parquet"

            if repo_path in repo_files:
                print(f"[Metrics {date_str}] Уже заархивирован. Пропуск.")
                continue

            tmp_parquet = download_and_convert_metrics_day(SYMBOL, date_str)
            if tmp_parquet:
                temp_files.append(tmp_parquet)
                operations.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=tmp_parquet))

        if operations:
            try:
                _hf_commit_with_retry(
                    api,
                    operations,
                    f"Archive futures OI metrics for {SYMBOL} ({len(operations)} days)",
                    repo_files=repo_files,
                )
                print(f"[Metrics ✓] Загружено дней в {HF_REPO_ID}: {len(operations)}")
            except Exception as batch_err:
                print(f"[Metrics !] Пакетный коммит не прошёл ({batch_err}), загружаем по одному дню...")
                for op in operations:
                    try:
                        _hf_commit_with_retry(api, [op], f"Archive futures OI metric {op.path_in_repo}", repo_files=repo_files)
                        print(f"[Metrics ✓] Загружен {op.path_in_repo}")
                    except Exception as one_err:
                        print(f"[Metrics !] Пропуск {op.path_in_repo}: {one_err}")
        else:
            print("[Metrics =] Все доступные метрики уже в архиве.")
    finally:
        for p in temp_files:
            if os.path.exists(p):
                os.remove(p)
        gc.collect()


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================
def sync_closed_days():
    if not HF_TOKEN or not HF_REPO_ID:
        raise RuntimeError("Не заданы переменные окружения HF_TOKEN или HF_REPO_ID!")

    api = HfApi(token=HF_TOKEN)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", exist_ok=True)
            break
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            time.sleep(5 * attempt)

    repo_files = _list_repo_files_with_retry(api)
    now_utc = datetime.now(timezone.utc)

    # 1. Спотовые сделки (чистим чанки, кладём full.parquet)
    sync_spot_closed_days(api, repo_files, now_utc)

    # 2. Фьючерсные сделки USDT-M (полные тики ликвидаций и плечей)
    sync_futures_trades_days(api, repo_files, now_utc)

    # 3. Фьючерсные метрики (Open Interest + Long/Short)
    sync_futures_metrics_days(api, repo_files, now_utc)


if __name__ == "__main__":
    print(f"=== Старт авто-архиватора для {SYMBOL} (глубина: {DAYS_BACK} дн.) ===")
    sync_closed_days()
    print("=== Архивация успешно завершена ===")
