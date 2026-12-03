import os
import gc
import sys
import json
import time
import signal
import shutil
import asyncio
import websockets
import pandas as pd
from datetime import datetime, timezone
from huggingface_hub import HfApi, CommitOperationAdd

# Отключаем лишние кэш-прогрессы HF на раннере и включаем мгновенный вывод логов
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# --- НАСТРОЙКИ ---
SYMBOL = os.getenv("SYMBOL", "adausdt").lower()
SPOT_WS_URL = f"wss://data-stream.binance.vision:443/ws/{SYMBOL}@trade"
FUTURES_WS_URLS = [
    f"wss://fstream.binance.com/market/ws/{SYMBOL}@aggTrade",
    f"wss://fstream.binance.com/ws/{SYMBOL}@aggTrade",
]
STREAM_FUTURES = os.getenv("STREAM_FUTURES", "1").strip() not in ("0", "false", "False")

HF_TOKEN = os.getenv("HF_TOKEN")
HF_REPO_ID = os.getenv("HF_REPO_ID", "movielogline/trade")

# Короткие 55-минутные смены — не ловят обрыв эфемерных VM GitHub Actions
RUN_DURATION_SEC = int(os.getenv("RUN_SECONDS", 3300))     # 55 минут = 3300 сек
FLUSH_INTERVAL_SEC = int(os.getenv("FLUSH_SECONDS", 600))  # Сброс каждые 10 минут
MAX_BUFFER_TICKS = 50_000

STAGE_DIR = "hf_stage"


def flush_to_huggingface(spot_batch: list, fut_batch: list, api: HfApi) -> bool:
    """Конвертирует накопленные буферы (Spot + Futures) в Parquet и отправляет единым атомарным коммитом на HF."""
    if not spot_batch and not fut_batch:
        return True

    chunk_time = datetime.now(timezone.utc).strftime("%H%M%S")
    if os.path.exists(STAGE_DIR):
        shutil.rmtree(STAGE_DIR, ignore_errors=True)

    operations = []
    spot_count = len(spot_batch)
    fut_count = len(fut_batch)

    def _stage_batch(batch: list, folder_prefix: str):
        if not batch:
            return
        df = pd.DataFrame(batch)
        unit = "us" if int(df["time"].iloc[0]) > 10**15 else "ms"
        df["timestamp"] = pd.to_datetime(df["time"], unit=unit, utc=True)
        df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")

        for date_str, group in df.groupby("date_str"):
            out_dir = os.path.join(STAGE_DIR, folder_prefix, SYMBOL.upper(), date_str)
            os.makedirs(out_dir, exist_ok=True)
            local_path = os.path.join(out_dir, f"chunk_{chunk_time}.parquet")
            repo_path = f"{folder_prefix}/{SYMBOL.upper()}/{date_str}/chunk_{chunk_time}.parquet"

            group.drop(columns=["date_str"]).to_parquet(local_path, compression="snappy", index=False)
            operations.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=local_path))

        del df

    try:
        _stage_batch(spot_batch, "ticks")
        _stage_batch(fut_batch, "futures_ticks")
        gc.collect()

        if not operations:
            return True

        print(
            f"[{chunk_time} UTC] Сброс: Spot={spot_count:,} | Futures={fut_count:,} "
            f"(файлов: {len(operations)}). Отправка в {HF_REPO_ID}..."
        )

        for attempt in range(1, 4):
            try:
                api.create_commit(
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    operations=operations,
                    commit_message=f"Stream {SYMBOL.upper()} {chunk_time} UTC (spot={spot_count}, fut={fut_count})",
                )
                print(f"[HuggingFace ✓] Успешно загружено в {HF_REPO_ID}!")
                return True
            except Exception as e:
                if attempt < 3:
                    print(f"[!] Повтор коммита ({attempt}/3): {e}")
                    time.sleep(5 * attempt)
                else:
                    print(f"[!] Ошибка загрузки на HuggingFace: {e}")
                    return False
    finally:
        shutil.rmtree(STAGE_DIR, ignore_errors=True)
        gc.collect()


async def collect_spot_ws(spot_buffer: list, stop_event: asyncio.Event, deadline: float):
    """Асинхронный сборщик спотовых тиков (Binance Vision WebSocket)."""
    while not stop_event.is_set() and time.monotonic() < deadline:
        try:
            async with websockets.connect(
                SPOT_WS_URL, ping_interval=20, ping_timeout=20, close_timeout=5
            ) as ws:
                print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] Spot WS подключен, поток идёт...")
                while not stop_event.is_set() and time.monotonic() < deadline:
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        data = json.loads(raw_msg)
                        if "p" not in data or "q" not in data:
                            continue
                        price = float(data["p"])
                        qty = float(data["q"])
                        spot_buffer.append({
                            "trade_id": int(data["t"]),
                            "price": price,
                            "qty": qty,
                            "quote_qty": price * qty,
                            "time": int(data["T"]),
                            "is_buyer_maker": bool(data["m"]),
                            "is_best_match": bool(data.get("M", True)),
                        })
                    except asyncio.TimeoutError:
                        pass
        except Exception as e:
            if stop_event.is_set() or time.monotonic() >= deadline:
                break
            print(f"[!] Сбой Spot WS: {e}. Переподключение через 5 сек...")
            await asyncio.sleep(5)


async def collect_futures_ws(fut_buffer: list, stop_event: asyncio.Event, deadline: float):
    """Асинхронный сборщик фьючерсных тиков USDT-M (aggTrade)."""
    url_idx = 0
    while not stop_event.is_set() and time.monotonic() < deadline:
        ws_url = FUTURES_WS_URLS[url_idx % len(FUTURES_WS_URLS)]
        try:
            async with websockets.connect(
                ws_url, ping_interval=20, ping_timeout=20, close_timeout=5
            ) as ws:
                print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] Futures WS подключен ({ws_url.split('binance.com')[1]}), поток идёт...")
                while not stop_event.is_set() and time.monotonic() < deadline:
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        data = json.loads(raw_msg)
                        if "p" not in data or "q" not in data:
                            continue
                        price = float(data["p"])
                        qty = float(data["q"])
                        fut_buffer.append({
                            "trade_id": int(data.get("a") or data.get("t")),
                            "price": price,
                            "qty": qty,
                            "quote_qty": price * qty,
                            "time": int(data["T"]),
                            "is_buyer_maker": bool(data["m"]),
                        })
                    except asyncio.TimeoutError:
                        pass
        except Exception as e:
            if stop_event.is_set() or time.monotonic() >= deadline:
                break
            err_str = str(e)
            if "451" in err_str:
                print(f"[Futures !] HTTP 451 (гео-блок US IP для fstream.binance.com на этом раннере). Фьючерсный WS остановлен, спот работает дальше.")
                return
            url_idx += 1
            print(f"[!] Сбой Futures WS: {e}. Переподключение через 5 сек...")
            await asyncio.sleep(5)


async def run_streamer():
    if not HF_TOKEN or not HF_REPO_ID:
        raise RuntimeError("Не заданы переменная окружения HF_TOKEN или HF_REPO_ID!")

    api = HfApi(token=HF_TOKEN)
    user = api.whoami()
    print(f"[HF ✓] Токен принят! Аккаунт: {user['name']}")
    api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", exist_ok=True)
    print(f"[HF ✓] Датасет '{HF_REPO_ID}' готов к приёму файлов.")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass  # На Windows пропускаем

    spot_buffer = []
    fut_buffer = []
    start_time = time.monotonic()
    deadline = start_time + RUN_DURATION_SEC
    last_flush = start_time
    flush_task: asyncio.Task | None = None

    async def flush_in_background(s_batch: list, f_batch: list):
        ok = await asyncio.to_thread(flush_to_huggingface, s_batch, f_batch, api)
        if not ok:
            if s_batch and len(spot_buffer) < MAX_BUFFER_TICKS:
                space_s = MAX_BUFFER_TICKS - len(spot_buffer)
                spot_buffer[:0] = s_batch[-space_s:]
            if f_batch and len(fut_buffer) < MAX_BUFFER_TICKS:
                space_f = MAX_BUFFER_TICKS - len(fut_buffer)
                fut_buffer[:0] = f_batch[-space_f:]

    print(
        f"[Start] Символ: {SYMBOL.upper()} | Смена: {RUN_DURATION_SEC / 60:.0f} мин. "
        f"| Сброс каждые {FLUSH_INTERVAL_SEC} сек. | Futures WS: {'ON' if STREAM_FUTURES else 'OFF'}"
    )

    ws_tasks = [asyncio.create_task(collect_spot_ws(spot_buffer, stop_event, deadline))]
    if STREAM_FUTURES:
        ws_tasks.append(asyncio.create_task(collect_futures_ws(fut_buffer, stop_event, deadline)))

    try:
        while not stop_event.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            has_data = bool(spot_buffer or fut_buffer)
            need_flush = (
                (now - last_flush >= FLUSH_INTERVAL_SEC)
                or (len(spot_buffer) >= MAX_BUFFER_TICKS)
                or (len(fut_buffer) >= MAX_BUFFER_TICKS)
            )
            if has_data and need_flush:
                if flush_task is None or flush_task.done():
                    if flush_task is not None and flush_task.exception():
                        print(f"[!] Фоновая ошибка сброса: {flush_task.exception()}")
                    # Копируем и очищаем ССЫЛКИ НА МЕСТЕ (.clear), не пересоздавая список!
                    s_batch = spot_buffer[:]
                    f_batch = fut_buffer[:]
                    spot_buffer.clear()
                    fut_buffer.clear()
                    last_flush = now
                    flush_task = asyncio.create_task(flush_in_background(s_batch, f_batch))
    finally:
        stop_event.set()
        await asyncio.gather(*ws_tasks, return_exceptions=True)
        if flush_task is not None and not flush_task.done():
            print("[Shutdown] Ожидание завершения фоновой отправки...")
            await flush_task
        if spot_buffer or fut_buffer:
            print("[Shutdown] Сброс финального хвоста тиков перед завершением...")
            await asyncio.to_thread(flush_to_huggingface, spot_buffer[:], fut_buffer[:], api)
            spot_buffer.clear()
            fut_buffer.clear()
        print("[✓] Смена завершена штатно.")


if __name__ == "__main__":
    asyncio.run(run_streamer())
