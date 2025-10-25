from burst_processor import BurstProcessor
import os
import json
import queue
import threading
from datetime import datetime
import time
from typing import Optional, Dict, Any, List
from burst_processor import State


class ZScoreStatCollector:
    def __init__(self,
                 price_provider,
                 trade_executor=None,
                 log_dir="logs",
                 z_enter=1.5,
                 z_exit=0.3,
                 min_burst_duration_s=0.2,
                 cooldown_after_burst_s=5.0,
                 max_burst_duration_s=50.0,
                 profit_target_pct=0.06,
                 stop_loss_pct=-0.34,
                 use_profit_exit=True,
                 use_zscore_exit=True,
                 max_queue_size=100000,
                 log_path=None,
                 worker_count=8,
                 max_order_workers=10,
                 debug_level=0,
                 on_exit_callback=None):
        """
        Инициализация коллектора с поддержкой реальной торговли.
        Все проверки выхода делегируются в BurstProcessor.
        """
        self.debug_level = debug_level
        self.price_provider = price_provider
        self.trade_executor = trade_executor
        self.on_exit_callback = on_exit_callback

        # Если есть trade_executor, прописываем callback
        if self.trade_executor is not None:
            self.trade_executor.on_order_result = self.handle_order_result

        self.real_trading = trade_executor is not None
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Параметры thresholds
        self.z_enter = z_enter
        self.z_exit = z_exit
        self.min_burst_duration_s = min_burst_duration_s
        self.cooldown_after_burst_s = cooldown_after_burst_s
        self.max_burst_duration_s = max_burst_duration_s
        self.profit_target_pct = profit_target_pct
        self.stop_loss_pct = stop_loss_pct
        self.use_profit_exit = use_profit_exit
        self.use_zscore_exit = use_zscore_exit

        # Лог-файл
        if log_path:
            self.log_path = log_path
        else:
            log_type = "real_trades" if self.real_trading else "simulated_trades"
            self.log_path = os.path.join(
                log_dir,
                f"{log_type}_{datetime.utcnow().strftime('%Y-%m-%dT%H%M%SZ')}.txt"
            )

        # === Инициализация BurstProcessor с флагами выхода ===
        self._burst_processor = BurstProcessor(
            z_enter=z_enter,
            z_exit=z_exit,
            min_duration_s=min_burst_duration_s,
            cooldown_s=cooldown_after_burst_s,
            max_duration_s=max_burst_duration_s,
            profit_target_pct=profit_target_pct,
            stop_loss_pct=stop_loss_pct,
            use_profit_exit=use_profit_exit,
            use_zscore_exit=use_zscore_exit

        )
        self._burst_processor.price_provider = self.price_provider

        # Активные позиции (для real_trading)
        self.active_positions: Dict[str, Any] = {}

        # Лок для collector-а и флаги завершения
        self._lock = threading.RLock()
        self._shutdown = False
        self._worker_shutdown = False

        # Логирование
        self._log_queue = queue.Queue(maxsize=max_queue_size)
        self._log_thread = threading.Thread(target=self._log_worker, daemon=True)
        self._log_thread.start()

        # Потоки-обработчики Z-score
        self._zscore_queue = queue.Queue(maxsize=10000)
        self._worker_count = worker_count
        self._worker_threads: List[threading.Thread] = []
        for i in range(self._worker_count):
            t = threading.Thread(target=self._zscore_worker, args=(i,), daemon=True)
            t.start()
            self._worker_threads.append(t)

        # Статистика коллектора (не путать со статистикой BurstProcessor)
        self.stats = {
            "real_trades_opened": 0,
            "real_trades_closed": 0,
            "failed_trades": 0,
            "partial_executions": 0,
            "validation_errors": 0,
            "dropped_zscore_events": 0,
            "logged_bursts": 0,
            "dropped_logs": 0,
            "errors": 0,
            "exits_by_reason": {
                "zscore_exit": 0,
                "profit_target": 0,
                "stop_loss": 0,
                "timeout": 0,
                "zscore_reversal": 0,
                "order_fail": 0,
                "partial_fill": 0
            }
        }

        self._write_log_header()
        mode = "РЕАЛЬНАЯ ТОРГОВЛЯ" if self.real_trading else "ЭМУЛЯЦИЯ"
        print(f"[ZScoreCollector] ✅ Инициализирован в режиме: {mode}")
        print(f"[ZScoreCollector] Порог входа: {z_enter}, порог выхода: {z_exit}")
        print(f"[ZScoreCollector] Воркеры: {worker_count}, макс. ордеров: {max_order_workers}")

    def _zscore_worker(self, worker_id: int):
        """Фоновый поток для обработки Z-score событий."""
        while not self._worker_shutdown:
            try:
                event = self._zscore_queue.get(timeout=1.0)
                try:
                    self._process_zscore_impl(*event)
                except Exception as e:
                    with self._lock:
                        self.stats["errors"] += 1
                    print(f"[ZScoreCollector] ❌ Ошибка в воркере #{worker_id}: {e}")
                finally:
                    self._zscore_queue.task_done()
            except queue.Empty:
                if self._worker_shutdown:
                    break
                continue

    def _write_log_header(self):
        """Записывает заголовок в файл лога."""
        try:
            header = {
                "type": "trading_log" if self.real_trading else "simulation_log",
                "version": "3.0",
                "created_at": datetime.utcnow().isoformat(),
                "real_trading": self.real_trading,
                "config": {
                    "z_enter": self.z_enter,
                    "z_exit": self.z_exit,
                    "min_burst_duration_s": self.min_burst_duration_s,
                    "cooldown_after_burst_s": self.cooldown_after_burst_s,
                    "max_burst_duration_s": self.max_burst_duration_s,
                    "profit_target_pct": self.profit_target_pct,
                    "stop_loss_pct": self.stop_loss_pct,
                    "use_profit_exit": self.use_profit_exit,
                    "use_zscore_exit": self.use_zscore_exit
                }
            }
            with open(self.log_path, "a") as f:
                f.write(json.dumps(header, default=str) + "\n")
        except Exception as e:
            with self._lock:
                self.stats["errors"] += 1
            print(f"[ZScoreCollector] ❌ Ошибка при записи заголовка лога: {e}")

    def _log_worker(self):
        """Фоновый поток для безопасной записи логов."""
        while not self._shutdown:
            try:
                log_data = self._log_queue.get(timeout=1.0)
            except queue.Empty:
                if self._shutdown:
                    break
                continue

            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(log_data, default=str) + "\n")
                with self._lock:
                    self.stats["logged_bursts"] += 1
            except Exception as e:
                with self._lock:
                    self.stats["errors"] += 1
                print(f"[ZScoreCollector] ❌ Ошибка в потоке логирования: {e}")
            finally:
                self._log_queue.task_done()

    def _validate_position_sizes(self, position_sizes):
        """Валидация размеров позиций."""
        if not position_sizes or not position_sizes.get("feasible", False):
            return False
        required_fields = ["gate_amount", "bybit_amount"]
        return all(
            field in position_sizes
            and isinstance(position_sizes[field], (int, float))
            and position_sizes[field] > 0
            for field in required_fields
        )

    def _get_trade_sides(self, direction, is_opening=True):
        """Получить «стороны» для Gate и Bybit."""
        sides = {"gate_to_bybit": ("buy", "sell"), "bybit_to_gate": ("sell", "buy")}
        if direction not in sides:
            raise ValueError(f"Неизвестное направление: {direction}")
        gate_side, bybit_side = sides[direction]
        if not is_opening:
            gate_side = "sell" if gate_side == "buy" else "buy"
            bybit_side = "sell" if bybit_side == "buy" else "buy"
        return gate_side, bybit_side

    def _close_all_positions_sync(self):
        """Синхронное закрытие всех активных позиций."""
        if not self.active_positions:
            return
        print(f"[ZScoreCollector] 🔒 Закрытие {len(self.active_positions)} активных позиций…")
        closed = 0
        for pair in list(self.active_positions.keys()):
            try:
                self._close_real_trade_sync(pair)
                closed += 1
            except Exception as e:
                print(f"[ZScoreCollector] ❌ Ошибка закрытия {pair}: {e}")
        print(f"[ZScoreCollector] 🔒 Закрыто {closed}/{len(self.active_positions)} позиций")

    def shutdown(self):
        """Graceful shutdown: останавливаем воркеры, закрываем позиции, сбрасываем логи."""
        print("[ZScoreCollector] 🛑 Начинаем shutdown…")

        # Дожидаемся, пока очереди Z-score пустеют
        print("[ZScoreCollector] 🔄 Ждём, пока Z-score очередь опустеет…")
        self._zscore_queue.join()

        # Останавливаем воркеры
        self._worker_shutdown = True
        for t in self._worker_threads:
            t.join(timeout=2.0)

        # Закрываем позиции, если real_trading
        if self.real_trading and self.active_positions:
            self._close_all_positions_sync()

        # Корректно завершаем burst_processor

        self._burst_processor.shutdown()

        # Дожидаемся, пока лог-очередь опустеет, и останавливаем log‐поток
        self._log_queue.join()
        self._shutdown = True
        self._log_thread.join(timeout=2.0)

        print("[ZScoreCollector] ✅ Shutdown завершён")

    def has_active_burst(self, pair: str) -> bool:
        """Есть ли активный burst для пары?"""
        return self._burst_processor.has_active_burst(pair)

    def get_active_burst(self, pair: str) -> Optional[Dict]:
        """
        Возвращает копию текущего активного burst-а для пары,
        или None, если бурст для неё не активен.
        """
        return self._burst_processor.get_active_burst(pair)


    def _execute_real_trade(self, pair: str, direction: str, position_sizes: Dict[str, Any]):
        """Синхронный вызов trade_executor.place_order(…) для реальной торговли."""
        if not self.real_trading or not self.trade_executor:
            return

        # Блокировка на время проверки is_ready и отправки ордера
        trade_lock = threading.Lock()
        with trade_lock:
            try:
                # Проверяем, что executor готов
                if hasattr(self.trade_executor, "is_ready") and not self.trade_executor.is_ready():
                    print(f"[TRADE] ⚠️ TradeExecutor не готов для {pair}")
                    return

                print(f"[TRADE] 🚀 Открытие позиции {pair} {direction}")
                print(f"[TRADE] Размеры: Gate {position_sizes['gate_amount']}, Bybit {position_sizes['bybit_amount']}")

                gate_side, bybit_side = self._get_trade_sides(direction, is_opening=True)
                gate_order = self.trade_executor.place_order(self.trade_executor.gate, pair, gate_side,
                                                             position_sizes["gate_amount"])
                bybit_order = self.trade_executor.place_order(self.trade_executor.bybit, pair, bybit_side,
                                                              position_sizes["bybit_amount"])

                gate_success = (gate_order is not None)
                bybit_success = (bybit_order is not None)

                if gate_success and bybit_success:
                    with self._lock:
                        self.active_positions[pair] = {
                            "direction": direction,
                            "gate_order": gate_order,
                            "bybit_order": bybit_order,
                            "position_sizes": position_sizes,
                            "opened_at": time.time()
                        }
                        self.stats["real_trades_opened"] += 1
                    print(f"[TRADE] ✅ Позиция {pair} успешно открыта")
                    self._on_trade_opened(pair, True, direction, position_sizes)
                elif gate_success or bybit_success:
                    with self._lock:
                        self.stats["partial_executions"] += 1
                        self.stats["failed_trades"] += 1
                    print(f"[TRADE] ⚠️ Частичное исполнение {pair}, отменяем…")
                    if gate_success:
                        self.trade_executor.place_order(
                            self.trade_executor.gate,
                            pair,
                            "sell" if gate_side == "buy" else "buy",
                            position_sizes["gate_amount"],
                            reduce_only=True
                        )
                    if bybit_success:
                        self.trade_executor.place_order(
                            self.trade_executor.bybit,
                            pair,
                            "sell" if bybit_side == "buy" else "buy",
                            position_sizes["bybit_amount"],
                            reduce_only=True
                        )
                    print(f"[TRADE] ❌ Сделка {pair} отменена")
                    self._on_trade_opened(pair, False, direction, position_sizes)
                else:
                    with self._lock:
                        self.stats["failed_trades"] += 1
                    print(f"[TRADE] ❌ Не удалось открыть позицию {pair}")
                    self._on_trade_opened(pair, False, direction, position_sizes)
            except Exception as e:
                with self._lock:
                    self.stats["errors"] += 1
                    self.stats["failed_trades"] += 1
                print(f"[TRADE] ❌ Ошибка при открытии {pair}: {e}")
                self._on_trade_opened(pair, False, direction, position_sizes)

    def _close_real_trade_sync(self, pair: str):
        """Синхронное закрытие реальной позиции."""
        if not self.real_trading or pair not in self.active_positions:
            return
        try:
            pos = self.active_positions[pair]
            direction = pos["direction"]
            sizes = pos["position_sizes"]
            print(f"[TRADE] 🔒 Закрытие позиции {pair} {direction}")

            gate_close_side, bybit_close_side = self._get_trade_sides(direction, is_opening=False)
            self.trade_executor.place_order(self.trade_executor.gate,
                                           pair, gate_close_side,
                                           sizes["gate_amount"],
                                           reduce_only=True)
            self.trade_executor.place_order(self.trade_executor.bybit,
                                           pair, bybit_close_side,
                                           sizes["bybit_amount"],
                                           reduce_only=True)

            with self._lock:
                if pair in self.active_positions:
                    del self.active_positions[pair]
                self.stats["real_trades_closed"] += 1
            print(f"[TRADE] ✅ Позиция {pair} успешно закрыта")
        except Exception as e:
            with self._lock:
                self.stats["errors"] += 1
            print(f"[TRADE] ❌ Ошибка при закрытии {pair}: {e}")

    def _on_trade_opened(self, pair: str, success: bool, direction: str = None, position_sizes: Dict = None):
        """Колбек вызывается после завершения попытки открытия сделки"""
        if self.debug_level >= 1:
            status = "✅ успешно" if success else "❌ неудачно"
            print(f"[TRADE] 📞 Колбек: {pair} {status}")

        # Уведомляем BurstProcessor о результате
        if hasattr(self._burst_processor, 'on_trade_opened'):
            self._burst_processor.on_trade_opened(pair, success, direction, position_sizes)

    def _log_trade_completed(self, completed_burst: Dict[str, Any]):
        """Логирует завершённый burst в очередь лога."""
        try:
            trading_log = {
                "event_type": "trade_completed",
                "pair": completed_burst["pair"],
                "direction": completed_burst["direction"],
                "duration": completed_burst["duration"],
                "max_z": completed_burst["max_z"],
                "exit_reason": completed_burst["exit_reason"],
                "real_trading": self.real_trading,
                "position_sizes": completed_burst.get("position_sizes"),
                "start_prices": completed_burst.get("start_prices"),
                "exit_prices": completed_burst.get("exit_prices"),
                "timestamp": datetime.utcnow().isoformat()
            }
            # Блокирующая запись, чтобы точно уложиться в буфер
            self._log_queue.put(trading_log, block=True, timeout=1.0)
        except queue.Full:
            with self._lock:
                self.stats["dropped_logs"] += 1
            print(f"[ZScoreCollector] ⚠️ Не удалось залогировать завершение burst'а {completed_burst['pair']}")
        except Exception as e:
            with self._lock:
                self.stats["errors"] += 1
            print(f"[ZScoreCollector] ❌ Ошибка логирования: {e}")

    def handle_order_result(self, result: Dict[str, Any]):
        """Callback от trade_executor: фиксируем order_fail или partial_fill."""
        pair = result.get("symbol")
        state = self._burst_processor.get_state(pair)
        if state in (State.INIT, State.OPENING):
            return

        with self._lock:
            if not self._burst_processor.has_active_burst(pair):
                return

            order = result.get("order")
            if order is None:
                exit_reason = "order_fail"
                self.stats["failed_trades"] += 1
                self.stats["exits_by_reason"][exit_reason] += 1
            else:
                filled = order.get("filled", order.get("amount", 0))
                requested = result.get("requested_amount", 0)
                if filled < requested:
                    exit_reason = "partial_fill"
                    self.stats["partial_executions"] += 1
                    self.stats["exits_by_reason"][exit_reason] += 1
                else:
                    return

        # Если exit_reason установлен, завершить burst
        if exit_reason:
            completed = self._burst_processor.handle_external_exit(
                pair, exit_reason, result.get("timestamp", time.time())
            )
            if completed:
                self._log_trade_completed(completed)
                if self.on_exit_callback:
                    self.on_exit_callback(completed)
                threading.Thread(target=self._close_real_trade_sync,
                                 args=(pair,), daemon=True).start()

    def process_zscore(self,
                       pair: str,
                       z_score: float,
                       spread: float,
                       direction: str,
                       mid_price: float,
                       context_std: float,
                       timestamp: Optional[float] = None,
                       position_sizes: Optional[Dict] = None):
        """Обрабатывает новый Z-score-тик — кладёт его в очередь."""
        if timestamp is None:
            timestamp = time.time()
        try:
            self._zscore_queue.put_nowait(
                (pair, z_score, spread, direction, mid_price,
                 context_std, timestamp, position_sizes)
            )
        except queue.Full:
            with self._lock:
                self.stats["dropped_zscore_events"] += 1

    def _process_zscore_impl(self,
                             pair: str,
                             z_score: float,
                             spread: float,
                             direction: str,
                             mid_price: float,
                             context_std: float,
                             timestamp: Optional[float] = None,
                             position_sizes: Optional[Dict] = None):
        """Основная логика обработки Z-score событий с улучшенным логированием выхода."""

        if z_score is None or context_std is None:
            return
        if timestamp is None:
            timestamp = time.time()

        abs_z = abs(z_score)

        if self._burst_processor.has_active_burst(pair):
            # 1) проверяем, пора ли открывать позицию
            if self._burst_processor.should_open_trade(pair, timestamp):
                burst_state = self._burst_processor.get_active_burst(pair)
                if burst_state:
                    self._burst_processor.mark_trade_scheduled(pair)
                    burst_direction = burst_state["direction"]
                    if self.real_trading:
                        # Реальная торговля
                        if (self.trade_executor
                                and hasattr(self.trade_executor, "is_ready")
                                and self.trade_executor.is_ready()
                                and self._validate_position_sizes(burst_state.get("position_sizes"))):
                            threading.Thread(target=self._execute_real_trade,
                                             args=(pair, burst_direction, burst_state["position_sizes"]),
                                             daemon=True).start()
                    else:
                        # ✅ ЭМУЛЯЦИЯ: сразу помечаем как успешно "открытую"
                        self._burst_processor.on_trade_opened(pair, True, burst_direction,
                                                              burst_state.get("position_sizes"))
                        if self.debug_level >= 1:
                            print(f"[TRADE] ✅ Эмуляция: позиция {pair} {burst_direction} помечена как открытая")

            # 2) единый вызов should_exit с детальным логированием
            state = self._burst_processor.get_state(pair)
            if state in (State.INIT, State.OPENING):
                return
            current_profit = self._burst_processor._calculate_real_pnl(pair, timestamp)
            should_exit, reason_code, exit_detail = self._burst_processor.should_exit(pair, z_score, current_profit,
                                                                                      timestamp)

            if should_exit:
                # 🎯 НОВОЕ ДЕТАЛЬНОЕ ЛОГИРОВАНИЕ!
                print(f"[TRADE] 🎯 {pair} EXIT: {exit_detail}")

                completed = self._burst_processor.end_burst(
                    pair, reason_code,  # Передаем короткий код для статистики
                    final_z=z_score,
                    final_spread=spread,
                    final_profit_pct=current_profit,
                    timestamp=timestamp
                )
                if completed:
                    self._log_trade_completed(completed)
                    if self.on_exit_callback:
                        self.on_exit_callback(completed)

                    # ✅ ИСПРАВЛЕНИЕ: закрывать позицию только в реальной торговле
                    if self.real_trading:
                        threading.Thread(target=self._close_real_trade_sync,
                                         args=(pair,), daemon=True).start()
                    elif self.debug_level >= 1:
                        print(f"[TRADE] ✅ Эмуляция: позиция {pair} помечена как закрытая")
                return

            # 3) в противном случае просто обновляем burst
            self._burst_processor.update_burst(pair, z_score, spread, current_profit, timestamp)

        elif abs_z >= self._burst_processor.z_enter:
            # 4) создаём новый burst
            snapshot = {}
            try:
                snapshot = self.price_provider(pair) or {}
            except Exception as e:
                print(f"[ZScoreCollector] ⚠️ Ошибка получения price_snapshot для {pair}: {e}")
                snapshot = {}

            new_burst = self._burst_processor.start_burst(
                pair=pair,
                initial_z=z_score,
                direction=direction,
                spread=spread,
                mid_price=mid_price,
                context_std=context_std,
                profit_pct=None,
                timestamp=timestamp,
                position_sizes=position_sizes,
                price_snapshot=snapshot
            )
            if new_burst:
                print(f"[TRADE] ▶ START {pair} {direction}, Z={z_score:.4f}, {'REAL' if self.real_trading else 'SIM'}")

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            base_stats = self.stats.copy()
            burst_stats = self._burst_processor.get_stats()  # ← Под той же блокировкой

        return {
            "collector": base_stats,
            "burst": burst_stats,
            "active_positions": list(self.active_positions.keys()) if self.real_trading else [],
            "log_queue_size": self._log_queue.qsize(),
            "zscore_queue_size": self._zscore_queue.qsize(),
            "real_trading": self.real_trading,
            "time": datetime.utcnow().isoformat()
        }