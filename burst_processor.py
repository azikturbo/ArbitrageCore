import copy
import logging
import threading
import time
from datetime import datetime
from typing import Optional, Dict, List, Any, Tuple
from enum import Enum
logger = logging.getLogger('BurstProcessor')

class State(Enum):
    INIT = 1
    OPENING = 2
    OPENED = 3
    CLOSED = 4

class BurstProcessor:
    """Thread-safe класс для управления burst'ами Z-Score без asyncio"""

    def __init__(self,
                 z_enter: float = 1.5,
                 z_exit: float = 0.3,
                 min_duration_s: float = 0.15,
                 cooldown_s: float = 5.0,
                 max_duration_s: float = 30.0,
                 profit_target_pct: float = 0.06,
                 stop_loss_pct: float = -0.34,
                 use_profit_exit: bool = True,
                 use_zscore_exit: bool = True):
        self._lock = threading.RLock()

        # Конфигурация
        self.z_enter = z_enter
        self.z_exit = z_exit
        self.min_duration_s = min_duration_s
        self.cooldown_s = cooldown_s
        self.max_duration_s = max_duration_s
        self.profit_target_pct = profit_target_pct
        self.stop_loss_pct = stop_loss_pct
        self.use_profit_exit = use_profit_exit
        self.use_zscore_exit = use_zscore_exit

        # Основные структуры данных
        self._active_bursts: Dict[str, Dict[str, Any]] = {}
        self._completed_bursts: List[Dict[str, Any]] = []
        self._last_burst_end: Dict[str, float] = {}
        self.price_provider = None

        # Статистика
        self._stats = {
            "total_bursts": 0,
            "active_bursts": 0,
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

    def start_burst(self,
                    pair: str,
                    initial_z: float,
                    direction: str,
                    spread: float,
                    mid_price: float,
                    context_std: float,
                    profit_pct: Optional[float] = None,
                    timestamp: Optional[float] = None,
                    position_sizes: Optional[Dict] = None,
                    price_snapshot: Optional[Dict] = None
                    ) -> Optional[Dict]:
        """Создаёт новый burst, если все проверки пройдены."""
        if timestamp is None:
            timestamp = time.time()
        if context_std is None:
            return None

        with self._lock:
            # 1) кулдаун
            if pair in self._last_burst_end:
                if timestamp - self._last_burst_end[pair] < self.cooldown_s:
                    return None

            # 2) порог входа по Z
            if abs(initial_z) < self.z_enter:
                return None

            # 3) нет другого активного burst-а
            if pair in self._active_bursts:
                return None

            burst_state = {
                "pair": pair,
                "start_time": datetime.utcnow().isoformat(),
                "start_timestamp": timestamp,
                "last_timestamp": timestamp,
                "direction": direction,
                "z_values": [initial_z],
                "spread_values": [spread],
                "profit_pct_values": [profit_pct] if profit_pct is not None else [],
                "max_z": abs(initial_z),
                "max_spread": spread,
                "last_z": initial_z,
                "auc": 0.0,
                "mid_price": mid_price,
                "context_std": context_std,
                "start_profit_pct": profit_pct,
                "position_sizes": position_sizes,
                "start_prices": price_snapshot or {},
                "peak_timestamp": timestamp,
                "trade_open_scheduled": False,
                "state": State.INIT,
                "forced_exit": False,
                "exit_reason": None,
                "ending": False  # Признак, что мы уже начали завершение
            }

            self._active_bursts[pair] = burst_state
            self._stats["active_bursts"] += 1
            return copy.deepcopy(burst_state)

    def update_burst(self,
                     pair: str,
                     z_score: float,
                     spread: float,
                     profit_pct: Optional[float] = None,
                     timestamp: Optional[float] = None
                     ) -> Optional[Dict]:
        """Обновляет метрики активного burst-а."""
        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            if pair not in self._active_bursts:
                return None

            burst = self._active_bursts[pair]
            dt = timestamp - burst["last_timestamp"]
            burst["auc"] += abs(burst["last_z"]) * dt

            burst["z_values"].append(z_score)
            burst["spread_values"].append(spread)
            if profit_pct is not None:
                burst["profit_pct_values"].append(profit_pct)

            if abs(z_score) > burst["max_z"]:
                burst["max_z"] = abs(z_score)
                burst["peak_timestamp"] = timestamp
            if spread > burst["max_spread"]:
                burst["max_spread"] = spread

            burst["last_timestamp"] = timestamp
            burst["last_z"] = z_score

            return copy.deepcopy(burst)

    def _calculate_real_pnl(self, pair, timestamp=None):
        """
        Рассчитывает реальный PnL для активного burst на основе полного цикла арбитража.

        Правильная логика расчета:

        gate_to_bybit:
        - Доходы: start_prices["bybit"]["bid"] + current_snapshot["gate"]["bid"]
        - Расходы: start_prices["gate"]["ask"] + current_snapshot["bybit"]["ask"]

        bybit_to_gate:
        - Доходы: start_prices["gate"]["bid"] + current_snapshot["bybit"]["bid"]
        - Расходы: start_prices["bybit"]["ask"] + current_snapshot["gate"]["ask"]

        PnL = (total_income - total_expense) / total_expense

        Returns:
            float: PnL в процентах (0.05 = 5%) или None при ошибке
        """
        if timestamp is None:
            timestamp = time.time()

        try:
            # 1. Проверяем наличие активного burst
            if pair not in self._active_bursts:
                return None

            burst = self._active_bursts[pair]
            direction = burst.get("direction")

            if not direction:
                logger.error(f"[BurstProcessor] ❌ Отсутствует direction для {pair}")
                self.end_burst(pair, "missing_direction", timestamp=timestamp)
                return None

            # 2. Валидируем start_prices
            start_prices = burst.get("start_prices")
            if not self._validate_start_prices(start_prices, direction):
                logger.error(f"[BurstProcessor] ❌ Некорректные start_prices для {pair}")
                self.end_burst(pair, "invalid_start_prices", timestamp=timestamp)
                return None

            # 3. Проверяем наличие price_provider
            if self.price_provider is None:
                logger.error(f"[BurstProcessor] ❌ price_provider не установлен для {pair}")
                self.end_burst(pair, "missing_price_provider", timestamp=timestamp)
                return None

            # 4. Получаем текущие цены через price_provider
            try:
                current_snapshot = self.price_provider(pair)
            except Exception as e:
                logger.error(f"[BurstProcessor] ❌ Ошибка price_provider для {pair}: {e}")
                self.end_burst(pair, "pnl_calculation_error", timestamp=timestamp)
                return None

            if not self._validate_current_prices(current_snapshot):
                logger.error(f"[BurstProcessor] ❌ Некорректные текущие цены для {pair}")
                self.end_burst(pair, "invalid_current_prices", timestamp=timestamp)
                return None

            # 5. Расчет PnL по правильной бизнес-логике (4 цены)
            if direction == "gate_to_bybit":
                # Доходы: продали при открытии на Bybit + продадим при закрытии на Gate
                total_income = start_prices["bybit"]["bid"] + current_snapshot["gate"]["bid"]
                # Расходы: купили при открытии на Gate + купим при закрытии на Bybit
                total_expense = start_prices["gate"]["ask"] + current_snapshot["bybit"]["ask"]

            elif direction == "bybit_to_gate":
                # Доходы: продали при открытии на Gate + продадим при закрытии на Bybit
                total_income = start_prices["gate"]["bid"] + current_snapshot["bybit"]["bid"]
                # Расходы: купили при открытии на Bybit + купим при закрытии на Gate
                total_expense = start_prices["bybit"]["ask"] + current_snapshot["gate"]["ask"]

            else:
                logger.error(f"[BurstProcessor] ❌ Неизвестное направление {direction} для {pair}")
                self.end_burst(pair, "unknown_direction", timestamp=timestamp)
                return None

            # 6. Проверяем корректность цен для расчета
            if total_income <= 0 or total_expense <= 0:
                logger.error(f"[BurstProcessor] ❌ Некорректные суммы для расчета PnL {pair}: "
                             f"income={total_income}, expense={total_expense}")
                self.end_burst(pair, "invalid_totals_for_pnl", timestamp=timestamp)
                return None

            # 7. Расчет PnL как относительного значения
            profit_pct = (total_income - total_expense) / total_expense

            # 8. Проверяем на разумность результата
            if abs(profit_pct) > 0.5:  # Более 50% прибыли/убытка - подозрительно для арбитража
                logger.warning(f"[BurstProcessor] ⚠️ Экстремальный PnL для {pair}: {profit_pct:.2%}")
                # Не закрываем burst, но логируем

            return profit_pct

        except Exception as e:
            logger.error(f"[BurstProcessor] ❌ Неожиданная ошибка расчета PnL для {pair}: {e}")
            self.end_burst(pair, "pnl_calculation_error", timestamp=timestamp)
            return None

    def _validate_start_prices(self, start_prices, direction):
        """
        Валидирует структуру start_prices в зависимости от направления.

        Args:
            start_prices: словарь с ценами входа
            direction: направление торговли

        Returns:
            bool: True если структура корректна
        """
        if not start_prices or not isinstance(start_prices, dict):
            return False

        required_exchanges = ["gate", "bybit"]
        required_prices = ["ask", "bid"]

        for exchange in required_exchanges:
            if exchange not in start_prices:
                return False

            exchange_data = start_prices[exchange]
            if not isinstance(exchange_data, dict):
                return False

            for price_type in required_prices:
                if price_type not in exchange_data:
                    return False

                price = exchange_data[price_type]
                if not isinstance(price, (int, float)) or price <= 0:
                    return False

        # Дополнительная проверка: ask должен быть больше bid
        for exchange in required_exchanges:
            ask = start_prices[exchange]["ask"]
            bid = start_prices[exchange]["bid"]
            if ask <= bid:
                logger.warning(f"[BurstProcessor] ⚠️ Некорректный спред на {exchange}: ask={ask} <= bid={bid}")
                return False

        return True

    def _validate_current_prices(self, current_snapshot):
        """
        Валидирует структуру текущих цен от price_provider.

        Args:
            current_snapshot: результат вызова price_provider(pair)

        Returns:
            bool: True если структура корректна
        """
        if not current_snapshot or not isinstance(current_snapshot, dict):
            return False

        required_exchanges = ["gate", "bybit"]
        required_fields = ["ask", "bid"]

        for exchange in required_exchanges:
            if exchange not in current_snapshot:
                return False

            exchange_data = current_snapshot[exchange]
            if not isinstance(exchange_data, dict):
                return False

            for field in required_fields:
                if field not in exchange_data:
                    return False

                value = exchange_data[field]
                if not isinstance(value, (int, float)) or value <= 0:
                    return False

            # Проверяем корректность спреда
            ask = exchange_data["ask"]
            bid = exchange_data["bid"]
            if ask <= bid:
                logger.warning(f"[BurstProcessor] ⚠️ Некорректный текущий спред на {exchange}: ask={ask} <= bid={bid}")
                return False

        return True

    def should_exit(self,
                    pair: str,
                    z_score: float,
                    profit_pct: Optional[float] = None,
                    timestamp: Optional[float] = None
                    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Проверяет условия выхода. Возвращает: (should_exit, reason_code, detailed_reason)"""
        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            burst = self._active_bursts.get(pair)
            if not burst or burst["state"] in (State.INIT, State.OPENING):
                return False, None, None
            duration = timestamp - burst["start_timestamp"]

            # 1) profit/stop-loss (если включено)
            if self.use_profit_exit and profit_pct is not None:
                if profit_pct >= self.profit_target_pct:
                    reason_code = "profit_target"
                    detail = f"profit_target ({profit_pct:+.1%} ≥ {self.profit_target_pct:+.1%} target)"
                    return True, reason_code, detail
                if profit_pct <= self.stop_loss_pct:
                    reason_code = "stop_loss"
                    detail = f"stop_loss ({profit_pct:+.1%} ≤ {self.stop_loss_pct:+.1%} stop)"
                    return True, reason_code, detail

            # 2) по таймауту
            if duration >= self.max_duration_s:
                reason_code = "timeout"
                detail = f"timeout ({duration:.1f}s ≥ {self.max_duration_s:.1f}s max)"
                return True, reason_code, detail

            # 3) разворот Z-score (смена знака)
            if self.use_zscore_exit and burst["z_values"]:
                initial_z = burst["z_values"][0]
                if initial_z * z_score < 0:
                    reason_code = "zscore_reversal"
                    detail = f"zscore_reversal ({initial_z:+.1f} → {z_score:+.1f}, direction changed)"
                    return True, reason_code, detail

            # 4) выход по Z-score
            if self.use_zscore_exit and abs(z_score) <= self.z_exit:
                reason_code = "zscore_exit"
                detail = f"zscore_exit (|{z_score:.2f}| ≤ {self.z_exit:.1f} exit)"
                return True, reason_code, detail

            return False, None, None

    def end_burst(self,
                  pair: str,
                  exit_reason: str,
                  final_z: Optional[float] = None,
                  final_spread: Optional[float] = None,
                  final_profit_pct: Optional[float] = None,
                  timestamp: Optional[float] = None
                  ) -> Optional[Dict]:
        """Завершает burst, возвращает его финальное состояние или None."""

        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            if pair not in self._active_bursts:
                return None
            burst = self._active_bursts[pair]

            # 1) Если уже помечено «ending = True», значит другой поток завершил раньше
            if burst.get("ending", False):
                return None
            burst["ending"] = True

            # 2) Проверяем минимальную длительность БЕЗ final_z
            duration = timestamp - burst["start_timestamp"]
            if duration < self.min_duration_s:
                # ✅ DEBUG LOG:
                if pair == "MAJORUSDT":
                    print(f"[DEBUG] ❌ {pair} слишком короткий burst: {duration:.3f}s < {self.min_duration_s}s")
                # слишком короткий burst — не логируем
                del self._active_bursts[pair]
                self._stats["active_bursts"] -= 1
                return None

            # 3) Если final_z пришёл, апдейтим профиль burst-а
            if final_z is not None:
                spread = final_spread if final_spread is not None else burst["spread_values"][-1]
                self.update_burst(pair, final_z, spread, final_profit_pct, timestamp)
                burst = self._active_bursts[pair]

            # 3.5) Получаем цены на момент выхода
            exit_prices = {}
            try:
                if self.price_provider:
                    exit_prices = self.price_provider(pair) or {}
            except Exception as e:
                logger.warning(f"[BurstProcessor] ⚠️ Ошибка получения exit_prices для {pair}: {e}")

            # 4) Заполняем поля завершённого burst-а
            burst.update({
                "end_z": final_z if final_z is not None else burst["last_z"],
                "end_profit_pct": (final_profit_pct
                                   if final_profit_pct is not None
                                   else (burst["profit_pct_values"][-1]
                                         if burst["profit_pct_values"] else None)),
                "end_time": datetime.utcnow().isoformat(),
                "end_timestamp": timestamp,
                "duration": duration,
                "forced_exit": True,
                "exit_reason": exit_reason,
                "exit_prices": exit_prices  # ← Добавляем цены на выходе
            })

            # 5) Обновляем статистику
            self._stats["exits_by_reason"][exit_reason] += 1
            self._stats["total_bursts"] += 1
            self._stats["active_bursts"] -= 1

            # 6) Сохраняем время окончания (для «кулдауна»)
            self._last_burst_end[pair] = timestamp

            completed = copy.deepcopy(burst)
            self._completed_bursts.append(completed)

            # 7) Ограничиваем размер списка завершенных burst'ов для предотвращения утечки памяти
            MAX_COMPLETED_BURSTS = 1000
            if len(self._completed_bursts) > MAX_COMPLETED_BURSTS:
                # Удаляем старые burst'ы (первые 100), оставляем последние 900
                self._completed_bursts = self._completed_bursts[100:]

            del self._active_bursts[pair]

            # ✅ DEBUG LOG:
            if pair == "MAJORUSDT":
                print(f"[DEBUG] ✅ {pair} burst завершен нормально: {exit_reason}, duration={duration:.3f}s")

            return completed

    def has_active_burst(self, pair: str) -> bool:
        """Возвращает True, если для данной пары есть активный burst."""
        with self._lock:
            result = pair in self._active_bursts  # ← СНАЧАЛА ПОЛУЧАЕМ РЕЗУЛЬТАТ
            return result


    def get_active_burst(self, pair: str) -> Optional[Dict]:
        """Возвращает копию текущего активного burst-а."""
        with self._lock:
            if pair in self._active_bursts:
                return copy.deepcopy(self._active_bursts[pair])
            return None

    def get_active_pairs(self) -> List[str]:
        """Возвращает список всех пар, у которых есть активный burst."""
        with self._lock:
            return list(self._active_bursts.keys())

    def should_open_trade(self, pair: str, timestamp: Optional[float] = None) -> bool:
        """Проверяет, пора ли открывать реальную позицию (после min_duration_s)."""
        if timestamp is None:
            timestamp = time.time()

        with self._lock:
            if pair not in self._active_bursts:
                return False
            burst = self._active_bursts[pair]
            duration = timestamp - burst["start_timestamp"]
            return duration >= self.min_duration_s and not burst.get("trade_open_scheduled", False)

    def mark_trade_scheduled(self, pair: str) -> bool:
        """Помечает, что для пары торговля уже запланирована."""
        with self._lock:
            if pair in self._active_bursts:
                burst = self._active_bursts[pair]
                burst["trade_open_scheduled"] = True
                burst["state"] = State.OPENING
                return True
            return False

    def on_trade_opened(self, pair: str, success: bool, direction: str, position_sizes: Dict):
        """Колбек от Collector — завершение попытки открытия."""
        with self._lock:
            burst = self._active_bursts.get(pair)
            if not burst:
                return
            if success:
                burst["state"] = State.OPENED      # <<< переводим в OPENED
            else:
                burst["state"] = State.CLOSED      # <<< при неудаче сразу закрываем

    def get_state(self, pair: str) -> State:
        """Возвращает текущее состояние burst-а или None."""
        with self._lock:
            burst = self._active_bursts.get(pair)
            return burst.get("state") if burst else None

    def handle_external_exit(self, pair: str, exit_reason: str,
                             timestamp: Optional[float] = None) -> Optional[Dict]:
        """Внешний вызов с форматированием стандартных причин."""
        if timestamp is None:
            timestamp = time.time()

        # Форматируем стандартные внешние причины для логирования
        detailed_reasons = {
            "order_fail": "order_fail (exchange error)",
            "partial_fill": "partial_fill (incomplete execution)",
            "system_shutdown": "system_shutdown (manual stop)"
        }

        detailed_reason = detailed_reasons.get(exit_reason, exit_reason)

        # Логируем внешний выход
        print(f"[TRADE] 🎯 {pair} EXIT: {detailed_reason}")

        with self._lock:
            if pair not in self._active_bursts:
                return None
            burst = self._active_bursts[pair]
            final_z = burst["last_z"]
            final_spread = burst["spread_values"][-1] if burst["spread_values"] else 0
            final_profit_pct = (burst["profit_pct_values"][-1]
                                if burst["profit_pct_values"] else None)

        # Передаем оригинальный короткий код для статистики
        return self.end_burst(pair, exit_reason, final_z, final_spread, final_profit_pct, timestamp)

    def get_stats(self) -> Dict[str, Any]:
        """Возвращает статистику и состояние BurstProcessor."""
        with self._lock:
            stats = copy.deepcopy(self._stats)
            stats.update({
                "active_pairs": list(self._active_bursts.keys()),
                "last_burst_end": copy.deepcopy(self._last_burst_end),
                "completed_bursts_count": len(self._completed_bursts)
            })
            return stats

    def cleanup_old_cooldowns(self, max_age_s: float = 3600,
                              timestamp: Optional[float] = None) -> int:
        """Удаляет записи из _last_burst_end старше max_age_s (необязательно)."""
        if timestamp is None:
            timestamp = time.time()
        with self._lock:
            cutoff = timestamp - max_age_s
            old = [p for p, t in self._last_burst_end.items() if t < cutoff]
            for p in old:
                del self._last_burst_end[p]
            return len(old)

    def shutdown(self):
        """Простая очистка ресурсов BurstProcessor"""
        with self._lock:
            # Принудительно завершаем все активные burst'ы
            for pair in list(self._active_bursts.keys()):
                self.end_burst(pair, "system_shutdown")

            # Очищаем структуры данных
            self._active_bursts.clear()
            self._last_burst_end.clear()

            print(f"[BurstProcessor] ✅ Shutdown: завершено {len(self._completed_bursts)} burst'ов")