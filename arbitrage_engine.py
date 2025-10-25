import time
import copy
import math
import threading
import queue
from arbitrage_buffer import PairHistory
from emulator import ZScoreStatCollector
from AdaptivePosition import AdaptivePositionCalculator


class ArbitrageEngine:
    def __init__(self, history_kwargs=None,
                 trade_executor=None,
                 target_usd_range=(8, 15),
                 max_balance_diff_pct=5.0,
                 min_spread_threshold=0.0045,
                 max_median_spread_pct=0.02,
                 min_burst_duration_s=0.15,
                 max_burst_duration_s=50.0,
                 cooldown_after_burst_s=5.0,
                 debug_level=0,
                 profit_target_pct=0.045,
                 stop_loss_pct=-0.07,
                 use_profit_exit=True,
                 use_zscore_exit=False,
                 z_enter = 1.2,
                 z_exit = 0.3,
                 start_delay=30
                 ):
        """Инициализация арбитражного движка с поддержкой адаптивных размеров позиций"""

        if history_kwargs is None:
            history_kwargs = {
                'max_age_seconds': 90,
                'z_lookback_seconds': 15,
                'raw_spread_lookback_seconds': 20,
                'median_min_history_seconds': 20,
                'base_offset_lookback_seconds': 20,
                'halflife_zscore_seconds': 5,
                'halflife_offset_seconds': 10
            }

        hk = history_kwargs or {}
        self.history = PairHistory(**hk)

        # НОВЫЕ параметры для адаптивных размеров
        self.target_usd_range = target_usd_range
        self.max_balance_diff_pct = max_balance_diff_pct
        self.trade_executor = trade_executor

        # Существующие параметры
        self._start_delay = start_delay
        self._start_time = time.time()
        self.min_spread_threshold = min_spread_threshold
        self.log_min_thresh = math.log(1 + self.min_spread_threshold)
        self.debug_level = debug_level
        self.max_median_spread_pct = max_median_spread_pct
        self.z_enter = z_enter
        self.z_exit = z_exit
        self.use_profit_exit = use_profit_exit
        self.use_zscore_exit = use_zscore_exit
        self.max_burst_duration_s = max_burst_duration_s
        self.cooldown_after_burst_s = cooldown_after_burst_s

        # Управление cooldown'ами после закрытия burst'ов
        self._burst_close_requests = {}
        self._lock = threading.RLock()

        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 1: Инициализация AdaptivePositionCalculator
        try:
            self.position_calculator = AdaptivePositionCalculator()
            print(f"[ARB] ✅ AdaptivePositionCalculator инициализирован")
        except Exception as e:
            print(f"[ARB] ⚠️ Ошибка инициализации AdaptivePositionCalculator: {e}")
            self.position_calculator = None

        # Очередь для передачи событий в emulator
        self._emulator_queue = queue.Queue(maxsize=10000)
        self._emulator_shutdown = False

        # Расширенная статистика фильтров (добавлены новые поля)
        self.filter_stats = {
            "total_checks": 0,
            "passed_all_filters": 0,
            "filtered_by_no_data": 0,
            "filtered_by_base_offset": 0,
            "filtered_by_cooldown": 0,
            "filtered_by_startup_delay": 0,
            "filtered_by_stale_data": 0,
            "filtered_by_insufficient_history": 0,
            "filtered_by_missing_spreads": 0,
            "filtered_by_min_spread_threshold": 0,
            "filtered_by_spread": 0,
            "filtered_by_missing_zscore": 0,
            "filtered_by_zscore_conditions": 0,
            "filtered_by_missing_std": 0,
            "filtered_by_position_size": 0,
            "filtered_by_balance_diff": 0,
            "position_calculations": 0,
            "position_calculation_errors": 0,
            "emulator_calls": 0,
            "emulator_queue_drops": 0,
            "filter_rate": 0.0
        }

        def price_provider(pair):
            snap = self.history.get_snapshot(pair)
            return copy.deepcopy(snap if snap is not None else {})

        self.emulator = ZScoreStatCollector(
            price_provider=price_provider,
            trade_executor=self.trade_executor,
            z_enter=self.z_enter,
            z_exit=self.z_exit,
            profit_target_pct=profit_target_pct,
            stop_loss_pct=stop_loss_pct,
            min_burst_duration_s=min_burst_duration_s,
            on_exit_callback=self._on_burst_exit,
            use_profit_exit=self.use_profit_exit,
            use_zscore_exit=self.use_zscore_exit
        )

        # Поток для emulator
        self._emulator_thread = threading.Thread(target=self._emulator_worker, daemon=True)
        self._emulator_thread.start()

        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 2: Убрать дублированный print
        print(f"[ARB] ✅ ArbitrageEngine инициализирован с диапазоном ${target_usd_range[0]}-{target_usd_range[1]}, "
              f"макс. дисбаланс: {max_balance_diff_pct}%")

    def _emulator_worker(self):
        """Фоновый поток для обработки событий emulator"""
        while not self._emulator_shutdown:
            try:
                event = self._emulator_queue.get(timeout=1.0)
                try:
                    self.emulator.process_zscore(*event)
                except Exception as e:
                    print(f"[ARB] ❌ Ошибка в emulator worker: {e}")
                finally:
                    self._emulator_queue.task_done()
            except queue.Empty:
                continue

    def handle_data(self, source, data):
        pair = data["pair"]
        if 'spread' not in data and {'ask', 'bid'} <= data.keys():
            data['spread'] = data['bid'] - data['ask']
        self.history.add(pair, data, source)
        self.check_arbitrage(pair)

    def is_arb_opportunity_viable(self, pair, direction, min_profit_threshold=0.001, z_threshold=1.5):
        """
        Проверяет, является ли текущая арбитражная возможность жизнеспособной.

        Args:
            pair: Торговая пара
            direction: 'gate_to_bybit' или 'bybit_to_gate'
            min_profit_threshold: Минимальный порог прибыли (в %)
            z_threshold: Минимальный Z-score

        Returns:
            (bool, dict): (жизнеспособна ли, детали)
        """
        # Получить текущие данные
        data = self.history.get_current_arb_data(pair)
        if not data:
            if self.debug_level >= 2:
                print(f"[ARB] No arbitrage data for {pair}")
            return False, {"reason": "no_data"}

        # Получить соответствующие значения
        percent_key = f"percent_arb_{direction}"
        log_key = f"log_arb_{direction}"

        # Проверка минимальной прибыли
        current_arb = data.get(percent_key)
        if current_arb is None or current_arb < min_profit_threshold:
            if self.debug_level >= 3:
                print(f"[ARB] {pair} {direction}: profit {current_arb} below threshold {min_profit_threshold}")
            return False, {"reason": "below_threshold", "value": current_arb}

        # Проверка Z-score
        z_score = self.history.get_z_score_for_direction(pair, log_key, data.get(log_key))

        if z_score is None or z_score < z_threshold:

            if self.debug_level >= 1:
                print(f"[ARB DEBUG] {pair} {direction}: Z-score FAILED - "
                      f"z_score={z_score}, threshold={z_threshold}, "
                      f"profit={current_arb:.4%}")
            return False, {"reason": "low_zscore", "value": z_score}

        # Прошло все проверки - арбитраж возможен
        if self.debug_level >= 2:
            print(f"[ARB] {pair} {direction}: z-score {z_score} below threshold {z_threshold}")

        return True, {
            "percent_profit": current_arb,
            "z_score": z_score,
            "mid_price": data.get(f"mid_{'gate' if direction.startswith('gate') else 'bybit'}")
        }

    def _calculate_position_size(self, pair, snap):
        """
        Централизованный расчет размеров позиций

        Returns:
            dict: размеры позиций или None при ошибке
        """
        if not self.position_calculator:
            return None

        self.filter_stats["position_calculations"] += 1

        try:
            size_calc = self.position_calculator.calculate_optimal_size(
                pair, snap, self.target_usd_range
            )

            if self.debug_level >= 3:
                print(f"[ARB] {pair} размеры: {size_calc}")

            # Проверяем feasibility с детальным логированием
            if not size_calc.get('feasible', False):
                self.filter_stats["filtered_by_position_size"] += 1
                if self.debug_level >= 1:  # Показывать даже при низком debug_level
                    print(f"[ARB] Position calc FAILED for {pair}: {size_calc.get('reason')}")
                return None

            # Проверяем дисбаланс
            balance_diff_pct = size_calc.get('balance_diff_pct', 0)
            if balance_diff_pct > self.max_balance_diff_pct:
                self.filter_stats["filtered_by_balance_diff"] += 1
                if self.debug_level >= 2:
                    print(f"[ARB] {pair}: дисбаланс {balance_diff_pct:.1f}% > {self.max_balance_diff_pct}%")
                return None

            # Размеры прошли все проверки
            if self.debug_level >= 1:
                print(f"[ARB] ✅ {pair}: "
                      f"Gate {size_calc['gate_amount']:.1f} контр. (${size_calc['gate_usd']:.2f}), "
                      f"Bybit {size_calc['bybit_amount']:.3f} (${size_calc['bybit_usd']:.2f}), "
                      f"дисбаланс {balance_diff_pct:.1f}%")

            return size_calc

        except Exception as e:
            self.filter_stats["position_calculation_errors"] += 1
            print(f"[ARB] ⚠️ Ошибка расчета размеров для {pair}: {e}")
            return None

    def _is_pair_in_cooldown(self, pair):
        """Проверка, не в cooldown'е ли пара"""
        with self._lock:
            if pair in self._burst_close_requests:
                request = self._burst_close_requests[pair]
                elapsed = time.time() - request['timestamp']
                if elapsed < request['cooldown']:
                    return True  # Еще в cooldown'е
                else:
                    del self._burst_close_requests[pair]  # Cooldown истек
        return False

    def _on_burst_exit(self, completed_burst):
        """Callback от ZScoreStatCollector - вызывается в worker thread'е"""
        pair = completed_burst['pair']
        exit_reason = completed_burst.get('exit_reason', 'unknown')

        if self.debug_level >= 1:
            print(f"[ARB] 📤 Получен запрос на закрытие burst {pair}: {exit_reason}")

        # Быстро порождаем поток и не блокируем worker
        threading.Thread(
            target=self._handle_burst_exit,
            args=(pair, completed_burst),
            daemon=True
        ).start()

    def _handle_burst_exit(self, pair, completed_burst):
        """Обработка закрытия burst'а в отдельном потоке"""
        exit_reason = completed_burst.get('exit_reason', 'unknown')

        # Устанавливаем cooldown
        cooldown_time = self._get_cooldown_for_reason(exit_reason)
        with self._lock:
            self._burst_close_requests[pair] = {
                'reason': exit_reason,
                'timestamp': time.time(),
                'cooldown': cooldown_time
            }

        if self.debug_level >= 1:
            print(f"[ARB] 🔒 Burst {pair} закрыт ({exit_reason}), cooldown {cooldown_time}s")

    def _get_cooldown_for_reason(self, exit_reason):
        """Разные cooldown'ы для разных причин выхода"""
        cooldowns = {
            'profit_target': 2.0,  # Быстро можем открыть новый
            'zscore_exit': 3.0,  # Нормальный выход
            'timeout': 10.0,  # Что-то пошло не так
            'stop_loss': 15.0,  # Дольше ждем после убытка
            'order_fail': 30.0,  # Проблемы с торговлей
            'partial_fill': 20.0,  # Проблемы с исполнением
            'zscore_reversal': 5.0,  # Развернулся сигнал
        }
        return cooldowns.get(exit_reason, 5.0)  # По умолчанию 5 секунд

    def check_arbitrage(self, pair):
        self.filter_stats["total_checks"] += 1

        if self._is_pair_in_cooldown(pair):
            self.filter_stats["filtered_by_cooldown"] += 1
            return

        # Сразу проверяем наличие активного burst, чтобы не прерывать поток данных для эмулятора
        active_burst = self.emulator.has_active_burst(pair)

        snap = self.history.get_snapshot(pair) or {}
        if not snap.get('bybit') or not snap.get('gate'):
            self.filter_stats["filtered_by_no_data"] += 1
            return

        if time.time() - self._start_time < self._start_delay:
            self.filter_stats["filtered_by_startup_delay"] += 1
            return

        # Проверка возраста данных
        now = time.time()
        tb = snap['bybit']['timestamp']
        tg = snap['gate']['timestamp']
        staleness_threshold = 50.0  # секунды
        age_bybit = now - tb
        age_gate = now - tg
        if age_bybit > staleness_threshold or age_gate > staleness_threshold:
            print(f"[STALE-DEBUG] {pair}: Bybit {age_bybit:.1f}s, Gate {age_gate:.1f}s")
            self.filter_stats["filtered_by_stale_data"] += 1
            if not active_burst:
                return

        # Получаем данные для перекрестного анализа
        arb_data = self.history.get_current_arb_data(pair)
        if not arb_data:
            self.filter_stats["filtered_by_missing_spreads"] += 1
            return

        # --- НОВЫЙ ПРЕДФИЛЬТР: скорректированный спред относительно базового смещения ---
        log_gate = arb_data['log_arb_gate_to_bybit']
        log_bybit = arb_data['log_arb_bybit_to_gate']

        base_gate = self.history.get_base_offset(pair, 'gate_to_bybit')
        base_bybit = self.history.get_base_offset(pair, 'bybit_to_gate')

        corr_gate = log_gate - base_gate if log_gate is not None and base_gate is not None else None
        corr_bybit = log_bybit - base_bybit if log_bybit is not None and base_bybit is not None else None

        # если ни в одном направлении скорректированный лог-спред не превысил лог-порог — уходим
        if ((corr_gate is None or corr_gate < self.log_min_thresh) and
                (corr_bybit is None or corr_bybit < self.log_min_thresh)):
            self.filter_stats["filtered_by_base_offset"] += 1
            return
        # ------------------------------------------------------------------------------

        # Если есть активный burst, обрабатываем данные
        if active_burst:
            # Получаем текущий burst через новый API
            burst = self.emulator.get_active_burst(pair)
            if not burst:
                # Защита на случай, если burst уже исчез
                return
            direction = burst["direction"]
            log_key = f'log_arb_{direction}'
            z_score = self.history.get_z_score_for_direction(
                pair, log_key, arb_data.get(log_key))
            current_profit = arb_data.get(f'percent_arb_{direction}')

            # Получаем необходимые данные для emulator.process_zscore
            mid_price = arb_data.get(f"mid_{'gate' if direction.startswith('gate') else 'bybit'}")
            spread = arb_data.get(log_key)
            std_dev = self.history.get_std_for_direction(pair, log_key)

            if z_score is not None and std_dev is not None:
                # ✅ ИСПРАВЛЕНИЕ: Для активного burst НЕ пересчитываем position_sizes
                # Позиции уже сохранены в burst при его создании
                self.filter_stats["emulator_calls"] += 1
                try:
                    # Передаем None для position_sizes - они не нужны для обновления активного burst
                    self._emulator_queue.put_nowait((
                        pair,  # pair
                        z_score,  # z_score
                        spread,  # spread
                        direction,  # direction
                        mid_price,  # mid_price
                        std_dev,  # context_std
                        time.time(),  # timestamp
                        None  # ✅ position_sizes не нужны для обновления
                    ))
                except queue.Full:
                    self.filter_stats["emulator_queue_drops"] += 1
                    print(f"[ARB] ⚠️ Emulator queue full, dropping event for {pair}")
            else:
                # ✅ ЛОГИРУЕМ если нет z_score или std_dev, но НЕ блокируем передачу данных
                if self.debug_level >= 2:
                    print(f"[ARB] {pair}: нет z_score ({z_score}) или std_dev ({std_dev}) для активного burst")

            return  # Завершаем обработку, так как активный burst уже обслужен

        # Проверка истории для Z-score (только для новых возможностей)
        first = self.history.first_time.get(pair)
        if first is None or (time.time() - first) < self.history.z_lookback_seconds:
            self.filter_stats["filtered_by_insufficient_history"] += 1
            return

        # ✅ ИСПРАВЛЕНИЕ 1: УБРАНА избыточная первая проверка min_spread_threshold
        # Проверка минимального порога будет выполнена в is_arb_opportunity_viable()

        # Проверка медианных спредов бирж
        med_gate = self.history.get_median_raw_spread(pair, "gate")
        med_bybit = self.history.get_median_raw_spread(pair, "bybit")

        if (med_gate is None or med_gate > self.max_median_spread_pct) or \
                (med_bybit is None or med_bybit > self.max_median_spread_pct):
            self.filter_stats["filtered_by_spread"] += 1
            return

        # ✅ ИСПРАВЛЕНИЕ 2: Проверка арбитражных возможностей с правильной логикой
        # Проверяем оба направления на жизнеспособность
        viable_gate_to_bybit, gate_to_bybit_details = self.is_arb_opportunity_viable(
            pair, 'gate_to_bybit', self.min_spread_threshold, self.z_enter)

        viable_bybit_to_gate, bybit_to_gate_details = self.is_arb_opportunity_viable(
            pair, 'bybit_to_gate', self.min_spread_threshold, self.z_enter)

        # Проверяем, есть ли хотя бы одно прибыльное направление
        # Если НИ ОДНО направление не жизнеспособно - фильтруем
        if not (viable_gate_to_bybit or viable_bybit_to_gate):
            # Определяем причину фильтрации для более точной статистики
            gate_arb_percent = arb_data.get('percent_arb_gate_to_bybit')
            bybit_arb_percent = arb_data.get('percent_arb_bybit_to_gate')

            # Если обе прибыли ниже порога - это min_spread_threshold фильтр
            if ((gate_arb_percent is None or gate_arb_percent < self.min_spread_threshold) and
                    (bybit_arb_percent is None or bybit_arb_percent < self.min_spread_threshold)):
                self.filter_stats["filtered_by_min_spread_threshold"] += 1
            else:
                # Иначе это Z-score или другие условия
                self.filter_stats["filtered_by_zscore_conditions"] += 1
            return

        # Инициализация переменных для устранения предупреждений PyCharm
        direction = None
        log_key = None
        z_score = None
        details = None

        # Определяем направление арбитража для новой возможности
        if viable_gate_to_bybit:
            direction = 'gate_to_bybit'
            details = gate_to_bybit_details
            z_score = details.get("z_score")
            log_key = 'log_arb_gate_to_bybit'
        elif viable_bybit_to_gate:
            direction = 'bybit_to_gate'
            details = bybit_to_gate_details
            z_score = details.get("z_score")
            log_key = 'log_arb_bybit_to_gate'

        # Получаем необходимые данные для emulator.process_zscore
        mid_price = arb_data.get(f"mid_{'gate' if direction.startswith('gate') else 'bybit'}")
        spread = arb_data.get(log_key)
        std_dev = self.history.get_std_for_direction(pair, log_key)

        if z_score is None or std_dev is None:
            if z_score is None:
                self.filter_stats["filtered_by_missing_zscore"] += 1
            else:
                self.filter_stats["filtered_by_missing_std"] += 1
            return

        # Рассчитываем размеры позиций ТОЛЬКО для viable арбитражных возможностей
        position_sizes = self._calculate_position_size(pair, snap)

        # Строгая проверка: если размеры не рассчитались - не создаем новый burst
        if position_sizes is not None:
            self.filter_stats["emulator_calls"] += 1
            self.filter_stats["passed_all_filters"] += 1

            try:
                self._emulator_queue.put_nowait((
                    pair, z_score, spread, direction, mid_price,
                    std_dev, time.time(), position_sizes
                ))
            except queue.Full:
                self.filter_stats["emulator_queue_drops"] += 1
                print(f"[ARB] ⚠️ Emulator queue full, dropping event for {pair}")
        else:
            if self.debug_level >= 2:
                print(f"[ARB] {pair}: пропуск создания нового burst - position_sizes=None")

    def shutdown(self):
        """Graceful shutdown emulator thread"""
        print("[ARB] 🛑 Shutting down emulator thread...")
        self._emulator_shutdown = True
        self._emulator_queue.join()
        self._emulator_thread.join(timeout=2.0)
        if self._emulator_thread.is_alive():
            print("[ARB] ⚠️ Emulator thread did not shut down in time")
        print("[ARB] ✅ Emulator thread shutdown complete")

    def run(self, data_queue):
        from gate_ws import GateFeed
        from bybit_ws import BybitFeed

        gate_feed = GateFeed(on_data=lambda d: data_queue.put(("gate", d)))
        bybit_feed = BybitFeed(on_data=lambda d: data_queue.put(("bybit", d)))

        print(f"🚀 Запуск ArbitrageEngine с диапазоном ${self.target_usd_range[0]}-{self.target_usd_range[1]}...")
        last_stats = time.time()
        count = 0

        try:
            while True:
                source, data = data_queue.get()
                self.handle_data(source, data)
                count += 1

                now = time.time()
                if now - last_stats > 10:
                    h = self.history.get_stats()
                    e = self.emulator.get_stats()
                    fs = self.filter_stats

                    if fs["total_checks"] > 0:
                        fs["filter_rate"] = (fs["total_checks"] - fs["passed_all_filters"]) / fs["total_checks"] * 100
                        pass_rate = fs["passed_all_filters"] / fs["total_checks"] * 100

                    print(f"""
📊 Arbitrage Engine Stats (${self.target_usd_range[0]}-{self.target_usd_range[1]}):
   History: pairs={h['pairs_count']}, spreads_pairs={h['spreads_pairs_count']}
   Emulator: active_bursts={e['burst']['active_bursts']}, total={e['burst']['total_bursts']}
   Messages: {count / (now - last_stats):.1f} msg/s
   Emulator queue: {self._emulator_queue.qsize()}, drops: {fs['emulator_queue_drops']}

   Filter Stats (last period):
   Total checks: {fs['total_checks']}
   Passed all: {fs['passed_all_filters']} ({pass_rate:.1f}%)
   Filter rate: {fs['filter_rate']:.1f}%

   Filtered by:
   ├─ No data: {fs['filtered_by_no_data']}
   ├─ Cooldown: {fs['filtered_by_cooldown']}
   ├─ Startup delay: {fs['filtered_by_startup_delay']}
   ├─ Stale data: {fs['filtered_by_stale_data']}
   ├─ Base offset: {fs['filtered_by_base_offset']}                    # ← ДОБАВИТЬ
   ├─ Insufficient history: {fs['filtered_by_insufficient_history']}
   ├─ Missing spreads: {fs['filtered_by_missing_spreads']}
   ├─ Min spread threshold: {fs['filtered_by_min_spread_threshold']}
   ├─ Median spread too large: {fs['filtered_by_spread']}
   ├─ Missing Z-score: {fs['filtered_by_missing_zscore']}             # ← ИСПРАВИТЬ ЛОГИКУ
   ├─ Z-score conditions: {fs['filtered_by_zscore_conditions']}
   ├─ Missing std: {fs['filtered_by_missing_std']}                    # ← ИСПРАВИТЬ ЛОГИКУ
   ├─ Position size: {fs['filtered_by_position_size']}
   └─ Balance diff: {fs['filtered_by_balance_diff']}
   
   Position calculations: {fs['position_calculations']}
   Position calc errors: {fs['position_calculation_errors']}
   Emulator calls: {fs['emulator_calls']}
                    """.strip())

                    # Reset stats for next period
                    for key in fs:
                        if key != "filter_rate":
                            fs[key] = 0

                    last_stats = now
                    count = 0
        except KeyboardInterrupt:
            print("\n[ARB] Завершение работы...")
            self.shutdown()