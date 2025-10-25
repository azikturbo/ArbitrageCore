import threading
import time
import warnings
import numpy as np
import pandas as pd
from collections import deque


class PairHistory:
    def __init__(
            self,
            max_age_seconds: float = 90.0,
            cleanup_interval_seconds = None,
            z_lookback_seconds: float = 10.0,
            raw_spread_lookback_seconds: float = 25.0,
            median_min_history_seconds: float = 8.0,
            base_offset_lookback_seconds: float = 10.0,
            halflife_zscore_seconds: float = None,
            halflife_offset_seconds: float = None
    ):
        # Временные параметры — простые числа секунд
        self.max_age_seconds = max_age_seconds
        # Частота авто-очистки: по умолчанию 10% от max_age, но не менее 1 сек
        self.cleanup_interval_seconds = (
            float(cleanup_interval_seconds)
            if cleanup_interval_seconds is not None
            else max(self.max_age_seconds * 1.5, 1.0)
        )
        self.z_lookback_seconds = float(z_lookback_seconds)
        self.raw_spread_lookback_seconds = float(raw_spread_lookback_seconds)
        self.median_min_history_seconds = float(median_min_history_seconds)
        self.base_offset_lookback_seconds = float(base_offset_lookback_seconds)

        # Halflife parameters for EWM
        self.halflife_zscore_seconds = (
            float(halflife_zscore_seconds)
            if halflife_zscore_seconds is not None
            else self.z_lookback_seconds
        )
        self.halflife_offset_seconds = (
            float(halflife_offset_seconds)
            if halflife_offset_seconds is not None
            else self.base_offset_lookback_seconds
        )


        # Внутренний указатель времени последней очистки
        self._last_cleanup_time = time.time()

        # Потокобезопасность
        self._lock = threading.RLock()

        # История данных
        self.first_time = {}
        self.exchange_data = {}
        self.spreads_data = {}

        # Кэши
        self._df_cache = {}
        self._spread_cache = {}
        self._spread_cache_ttl = 3.0  # кеш спредов в секундах
        self._last_spread_cache_cleanup = time.time()
        self._df_cache_ttl = 2
        self._ewm_mean_cache = {}  # Кеш для EWM средних
        self._ewm_std_cache = {}  # Кеш для EWM стандартных отклонений
        self._zscore_components_ttl = 2.0  # TTL для статистических компонентов
        self._last_zscore_cache_cleanup = time.time()
        self._base_offset_cache = {}
        self._base_offset_cache_ttl = 3.0  # 5 секунд для base offset
        self._last_base_offset_cache_cleanup = time.time()

        # Статистика
        self.stats = {
            "adds": 0,
            "prunes": 0,
            "last_prune": 0,
            "errors": 0
        }

    def add(self, pair, record, exchange):
        #now_ts = datetime.utcnow().isoformat(sep=' ', timespec='milliseconds')
        #print(
            #f"[{now_ts}] ◀️ PairHistory.add: exch={exchange} pair={pair} bid={record.get('bid')} ask={record.get('ask')}")
        record_time = time.time()


        # 1. Короткая блокировка для авто-очистки
        with self._lock:
            if record_time - self._last_cleanup_time >= self.cleanup_interval_seconds:
                self._perform_auto_cleanup()
                self._last_cleanup_time = record_time
                if pair not in self.first_time:
                    self.first_time[pair] = record_time

        # 2. Проверка корректности ценовых данных БЕЗ блокировки
        if 'bid' in record and 'ask' in record:
            bid, ask = record.get('bid'), record.get('ask')
            if (bid is None or ask is None or
                    isinstance(bid, (int, float)) == False or
                    isinstance(ask, (int, float)) == False or
                    np.isnan(bid) or np.isnan(ask) or
                    bid <= 0 or ask <= 0):

                self.stats["invalid_data"] = self.stats.get("invalid_data", 0) + 1
                if self.stats["invalid_data"] % 100 == 0:  # Ограничиваем логирование
                    print(
                        f"[PairHistory] ⚠️ Некорректные ценовые данные для {pair} на {exchange}: bid={bid}, ask={ask}")
                return


        # 3. Короткая блокировка для добавления сырого тика
        try:
            with self._lock:
                # Создаем запись с временем от биржи
                data_record = {"time": record_time}
                # Копируем все поля из record, кроме timestamp (он уже использован)
                for key, value in record.items():
                    if key != "timestamp":
                        data_record[key] = value

                # Гарантируем наличие структуры для пары
                if pair not in self.exchange_data:
                    self.exchange_data[pair] = {}
                if pair not in self.spreads_data:
                    self.spreads_data[pair] = deque()

                # Гарантируем наличие структуры для биржи
                if exchange not in self.exchange_data[pair]:
                    self.exchange_data[pair][exchange] = deque()

                # Дополнительное восстановление:
                # Если ключ биржи существует, но deque None или поврежден - восстанавливаем
                if not isinstance(self.exchange_data[pair][exchange], deque):
                    self.exchange_data[pair][exchange] = deque()

                # Аналогично для spreads_data
                if not isinstance(self.spreads_data[pair], deque):
                    self.spreads_data[pair] = deque()

                # Добавляем данные
                self.exchange_data[pair][exchange].append(data_record)
                self.stats["adds"] += 1
                self._df_cache.pop(pair, None)
        except Exception as e:
            self.stats["errors"] += 1
            print(f"[PairHistory] ❌ Критическая ошибка при сохранении записи для {pair}: {type(e).__name__}: {e}")
            return

        # 4. Получаем данные для вычислений под короткой блокировкой
        try:
            with self._lock:
                # Проверяем наличие данных
                if (pair not in self.exchange_data or
                        'bybit' not in self.exchange_data[pair] or
                        'gate' not in self.exchange_data[pair]):
                    return

                bybit_data = self.exchange_data[pair]['bybit']
                gate_data = self.exchange_data[pair]['gate']

                if not bybit_data or not gate_data:
                    return

                # Копируем последние записи для вычислений БЕЗ блокировки
                b = bybit_data[-1].copy()
                g = gate_data[-1].copy()

            # 5. ВСЕ ВЫЧИСЛЕНИЯ БЕЗ БЛОКИРОВКИ (освобождаем другие потоки)
            try:
                # Проверка наличия необходимых полей
                if not ('bid' in b and 'ask' in b and 'bid' in g and 'ask' in g):
                    return

                # Проверка корректности значений
                if not all(isinstance(v, (int, float)) and v is not None and v > 0
                           for v in [b['bid'], b['ask'], g['bid'], g['ask']]):
                    return

                # Проверка на неразумно большие спреды
                gate_spread_pct = (g['ask'] - g['bid']) / g['bid'] if g['bid'] > 0 else float('inf')
                bybit_spread_pct = (b['ask'] - b['bid']) / b['bid'] if b['bid'] > 0 else float('inf')

                if gate_spread_pct > 0.1 or bybit_spread_pct > 0.1:  # Спред >10% считаем подозрительным
                    self.stats["wide_spreads"] = self.stats.get("wide_spreads", 0) + 1
                    if self.stats["wide_spreads"] % 100 == 0:
                        print(f"[PairHistory] ⚠️ Подозрительно широкий спред для {pair}: "
                              f"gate={gate_spread_pct:.2%}, bybit={bybit_spread_pct:.2%}")
                    # Но продолжаем обработку, просто логируем

                # Безопасно вычисляем средние цены
                mid_gate = (g['bid'] + g['ask']) / 2
                mid_bybit = (b['bid'] + b['ask']) / 2

                # Перекрестный анализ с защитой от ошибок
                arb_gate_to_bybit = b['bid'] - g['ask']
                arb_bybit_to_gate = g['bid'] - b['ask']

                percent_arb_gate_to_bybit = b['bid'] / g['ask'] - 1
                percent_arb_bybit_to_gate = g['bid'] / b['ask'] - 1

                # Ограничиваем значения отношений цен разумными пределами
                MIN_RATIO = 1e-6  # Меньше из-за возможного шума в данных
                MAX_RATIO = 1e6  # Более строгое ограничение

                # Проверка на экстремальные значения
                if (percent_arb_gate_to_bybit > 0.5 or percent_arb_bybit_to_gate > 0.5 or
                        percent_arb_gate_to_bybit < -0.5 or percent_arb_bybit_to_gate < -0.5):
                    self.stats["extreme_arb"] = self.stats.get("extreme_arb", 0) + 1
                    if self.stats["extreme_arb"] % 10 == 0:
                        print(f"[PairHistory] ⚠️ Экстремальное значение арбитража для {pair}: "
                              f"g→b={percent_arb_gate_to_bybit:.2%}, b→g={percent_arb_bybit_to_gate:.2%}")

                # Безопасно вычисляем отношения и логарифмы
                ratio_gate_to_bybit = min(MAX_RATIO, max(MIN_RATIO, b['bid'] / g['ask']))
                ratio_bybit_to_gate = min(MAX_RATIO, max(MIN_RATIO, g['bid'] / b['ask']))

                log_arb_gate_to_bybit = np.log(ratio_gate_to_bybit)
                log_arb_bybit_to_gate = np.log(ratio_bybit_to_gate)

                # Проверка результатов вычислений
                for value in [mid_gate, mid_bybit,
                              arb_gate_to_bybit, arb_bybit_to_gate,
                              percent_arb_gate_to_bybit, percent_arb_bybit_to_gate,
                              log_arb_gate_to_bybit, log_arb_bybit_to_gate]:
                    if np.isnan(value) or np.isinf(value):
                        raise ValueError(f"Обнаружено недопустимое значение NaN/Inf в результатах")

                # Используем время от более свежей записи
                spread_time = max(b['time'], g['time'])

                spread_record = {
                    'time': spread_time,  # Время от биржи, не текущее
                    'gate_bid': g['bid'],
                    'gate_ask': g['ask'],
                    'bybit_bid': b['bid'],
                    'bybit_ask': b['ask'],
                    'mid_gate': mid_gate,
                    'mid_bybit': mid_bybit,
                    'arb_gate_to_bybit': arb_gate_to_bybit,
                    'arb_bybit_to_gate': arb_bybit_to_gate,
                    'percent_arb_gate_to_bybit': percent_arb_gate_to_bybit,
                    'percent_arb_bybit_to_gate': percent_arb_bybit_to_gate,
                    'log_arb_gate_to_bybit': log_arb_gate_to_bybit,
                    'log_arb_bybit_to_gate': log_arb_bybit_to_gate
                }

                # 6. Короткая блокировка ТОЛЬКО для записи результата
                with self._lock:
                    if pair in self.spreads_data:
                        self.spreads_data[pair].append(spread_record)

            except (ZeroDivisionError, ValueError, OverflowError, ArithmeticError) as calc_e:
                self.stats["calculation_errors"] = self.stats.get("calculation_errors", 0) + 1
                if self.stats["calculation_errors"] % 100 == 0:
                    print(f"[PairHistory] ⚠️ Ошибка вычисления для {pair}: {type(calc_e).__name__}: {calc_e}")

        except (IndexError, KeyError) as inner_e:
            self.stats["data_access_errors"] = self.stats.get("data_access_errors", 0) + 1
            if self.stats["data_access_errors"] % 100 == 0:
                print(f"[PairHistory] ⚠️ Ошибка доступа к данным для {pair}: {type(inner_e).__name__}")
        except Exception as e:
            self.stats["errors"] += 1
            print(f"[PairHistory] ❌ Ошибка при расчете спредов для {pair}: {type(e).__name__}: {e}")

    def _perform_auto_cleanup(self):
        """Выполняет автоматическую очистку устаревших данных"""
        try:
            # Используем существующий метод _prune_all()
            self._prune_all()
            # Обновляем статистику
            self.stats["auto_cleanups"] = self.stats.get("auto_cleanups", 0) + 1
            if self.stats.get("auto_cleanups", 0) % 10 == 0:  # Логируем каждую 10-ю очистку
                print(f"[PairHistory] 🧹 Выполнена авто-очистка #{self.stats['auto_cleanups']}")
        except Exception as e:
            self.stats["errors"] += 1
            print(f"[PairHistory] ❌ Ошибка при выполнении авто-очистки: {e}")



    def _prune_old_conservative(self, pair, exchange):
        """
        Очищает устаревшие записи в self.exchange_data[pair][exchange],
        используя единую шкалу времени (time.time() + секунды).
        ИСПРАВЛЕНИЕ: НЕ удаляет ключи пар и бирж, только очищает старые данные.
        """
        now = time.time()
        cutoff = now - self.max_age_seconds

        # Проверяем, есть ли данные по паре и бирже
        if pair in self.exchange_data and exchange in self.exchange_data[pair]:
            data = self.exchange_data[pair][exchange]
            original_len = len(data)

            # Удаляем записи старше cutoff
            while data and data[0]['time'] < cutoff:
                data.popleft()

            # Если что-то удалено — инкрементируем счётчик
            if len(data) < original_len:
                self.stats["prunes"] = self.stats.get("prunes", 0) + 1

            # ✅ ИСПРАВЛЕНИЕ: НЕ удаляем ключи пар и бирж
            # Оставляем exchange_data[pair][exchange] как пустой deque() для будущих данных
            # Это позволит методу add() продолжать добавлять новые данные от этой биржи

            # Очищаем связанные кеши только если данных больше нет
            if not data:
                # Очищаем кеши спредов для этой пары и биржи
                self._clear_spread_cache_for_pair(pair, exchange)
                # НО НЕ удаляем ключи из exchange_data!

    def _prune_spreads_conservative(self, pair):
        """
        Очищает устаревшие записи в self.spreads_data[pair] по окну raw_spread_lookback_seconds.
        ИСПРАВЛЕНИЕ: НЕ удаляет ключи пар, только очищает старые данные.
        """
        now = time.time()
        # Чистим спреды ровно по их lookback-окну, а не по max_age_seconds
        cutoff = now - self.raw_spread_lookback_seconds

        with self._lock:
            if pair in self.spreads_data:
                data = self.spreads_data[pair]
                original_len = len(data)

                # Удаляем устаревшие записи (но НЕ удаляем сам ключ пары)
                while data and data[0]['time'] < cutoff:
                    data.popleft()

                # Если записи удалены — увеличиваем счётчик очисток
                if len(data) < original_len:
                    self.stats["prunes"] = self.stats.get("prunes", 0) + 1

                # ✅ ИСПРАВЛЕНИЕ: НЕ удаляем ключ пары из spreads_data
                # Оставляем spreads_data[pair] как пустой deque() для будущих данных
                # Это позволит методу add() продолжать добавлять новые спреды

                # Очищаем кеш DataFrame только если данных больше нет
                if not data:
                    self._df_cache.pop(pair, None)

    def _prune_old(self, pair, exchange):
        return self._prune_old_conservative(pair, exchange)

    def _prune_spreads(self, pair):
        return self._prune_spreads_conservative(pair)

    def _prune_all(self):
        try:
            start_time = time.time()
            self.stats["last_prune"] = start_time

            pairs_before = len(self.exchange_data)
            pairs_cleaned = 0
            records_removed = 0

            with self._lock:
                for pair in list(self.exchange_data.keys()):
                    for exchange in list(self.exchange_data[pair].keys()):
                        # Сохраняем количество записей до очистки
                        records_before = len(
                            self.exchange_data[pair][exchange]) if pair in self.exchange_data and exchange in \
                                                                   self.exchange_data[pair] else 0
                        self._prune_old_conservative(pair, exchange)
                        # Проверяем, сколько записей удалили
                        if pair in self.exchange_data and exchange in self.exchange_data[pair]:
                            records_after = len(self.exchange_data[pair][exchange])
                            records_removed += (records_before - records_after)
                        else:
                            records_removed += records_before

                for pair in list(self.spreads_data.keys()):
                    records_before = len(self.spreads_data[pair]) if pair in self.spreads_data else 0
                    self._prune_spreads_conservative(pair)
                    if pair in self.spreads_data:
                        records_after = len(self.spreads_data[pair])
                        records_removed += (records_before - records_after)
                    else:
                        records_removed += records_before
                        pairs_cleaned += 1

                # Очищаем кеши для пар, которые больше не существуют
                for pair in list(self._df_cache.keys()):
                    if pair not in self.spreads_data:
                        del self._df_cache[pair]

                # Очищаем просроченные записи в кешах
                now = time.time()
                self._cleanup_spread_cache(now)


            pairs_after = len(self.exchange_data)
            duration = time.time() - start_time

            # Логируем результаты очистки, если было что-то значимое
            if records_removed > 0 or pairs_cleaned > 0:
                print(f"[PairHistory] 🧹 Очистка завершена за {duration:.2f}с: "
                      f"удалено {records_removed} записей, очищено {pairs_cleaned} пар, "
                      f"осталось {pairs_after} пар")

        except Exception as e:
            self.stats["errors"] += 1
            print(f"[PairHistory] ❌ Ошибка при полной очистке: {e}")

    def _clear_df_cache_for_pair(self, pair):
        if pair in self._df_cache:
            del self._df_cache[pair]

    def _clear_spread_cache_for_pair(self, pair, exchange=None):
        keys_to_remove = []
        for key in list(self._spread_cache):
            if key[0] == pair and (exchange is None or key[1] == exchange):
                keys_to_remove.append(key)
        for key in keys_to_remove:
            del self._spread_cache[key]

    def get_last(self, pair, exchange):
        with self._lock:
            if (pair in self.exchange_data and exchange in self.exchange_data[pair] and
                    self.exchange_data[pair][exchange]):
                return self.exchange_data[pair][exchange][-1]
        return None

    def get_median_raw_spread(self, pair, exchange):
        """
        Получает медианный спред для пары на бирже за последние raw_spread_lookback_seconds.
        ИСПРАВЛЕНИЕ: Восстановлено корректное кеширование с TTL проверкой.
        """
        cache_key = (pair, exchange)
        now = time.time()

        with self._lock:
            # 1) Ленивая очистка кеша (не при каждом вызове!)
            if now - getattr(self, '_last_spread_cache_cleanup', 0) > 30.0:
                self._cleanup_spread_cache(now)
                self._last_spread_cache_cleanup = now

            # 2) Проверяем кеш с ВКЛЮЧЕННОЙ TTL проверкой
            if cache_key in self._spread_cache:
                cache_time, cached_value = self._spread_cache[cache_key]
                if now - cache_time < self._spread_cache_ttl:  # ← ИСПРАВЛЕНО: разкомментировано!
                    return cached_value
                # Если кеш устарел, удаляем запись для чистоты
                del self._spread_cache[cache_key]

            # 3) Кеш промах - вычисляем значение
            result = self._calculate_median_spread_impl(pair, exchange, now)

            # 4) Сохраняем результат в кеш (даже если None)
            self._spread_cache[cache_key] = (now, result)

            return result

    def _calculate_median_spread_impl(self, pair, exchange, now):
        """
        Внутренняя реализация расчета медианного спреда без кеширования.
        Вынесена в отдельный метод для чистоты кода.
        """
        # 1) Убедимся, что у нас есть данные
        if pair not in self.exchange_data or exchange not in self.exchange_data[pair]:
            return None

        data = self.exchange_data[pair][exchange]
        if not data:
            return None

        cutoff = now - self.raw_spread_lookback_seconds

        spreads = []
        oldest_time = float('inf')  # Изменено: начинаем с бесконечности

        # 2) Собираем все спреды за последние raw_spread_lookback_seconds
        for record in reversed(list(data)):  # Создаем копию для thread-safety
            ts = record['time']  # float-время от time.time()
            oldest_time = min(oldest_time, ts)

            if ts < cutoff:
                break

            bid = record.get('bid')
            ask = record.get('ask')
            if bid is None or ask is None or bid <= 0 or ask <= 0:
                continue

            mid = (bid + ask) / 2
            if mid <= 0:
                continue

            spreads.append((ask - bid) / mid)

        # 3) Проверяем, накопили ли мы достаточно истории
        if oldest_time == float('inf'):  # Нет валидных записей
            return None

        time_coverage = now - oldest_time
        if time_coverage < self.median_min_history_seconds or not spreads:
            return None

        # 4) Возвращаем медианный спред
        try:
            import statistics
            return statistics.median(spreads)
        except Exception as e:
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            print(f"[PairHistory] ⚠️ Ошибка расчета медианы для {pair}/{exchange}: {e}")
            return None

    def _cleanup_spread_cache(self, now):
        """
        Очищает устаревшие записи в кеше спредов.
        ОПТИМИЗАЦИЯ: Добавлена защита от утечки памяти и более эффективная очистка.
        """
        try:
            # 1) Удаляем записи старше 2×TTL
            cutoff_time = now - (self._spread_cache_ttl * 2)
            expired_keys = [
                key for key, (cache_time, _) in self._spread_cache.items()
                if cache_time < cutoff_time
            ]

            for key in expired_keys:
                del self._spread_cache[key]

            # 2) Ограничиваем общий размер кеша
            max_cache_size = 1000  # Разумный лимит (396 пар × 2 биржи = ~800 записей)
            if len(self._spread_cache) > max_cache_size:
                # Удаляем самые старые записи
                sorted_items = sorted(
                    self._spread_cache.items(),
                    key=lambda item: item[1][0]  # Сортируем по времени кеширования
                )
                # Удаляем 20% самых старых записей
                items_to_remove = int(len(sorted_items) * 0.2)
                for key, _ in sorted_items[:items_to_remove]:
                    del self._spread_cache[key]

            # 3) Логируем только значительные очистки
            if len(expired_keys) > 10 or len(self._spread_cache) > max_cache_size * 0.9:
                print(f"[PairHistory] 🧹 Очищен spread кеш: удалено {len(expired_keys)} устаревших записей, "
                      f"осталось {len(self._spread_cache)} записей")

        except Exception as e:
            print(f"[PairHistory] ⚠️ Ошибка при очистке spread кеша: {e}")

    def get_current_arb_data(self, pair):
        with self._lock:
            if pair in self.spreads_data and self.spreads_data[pair]:
                last = self.spreads_data[pair][-1]
                return {k: last.get(k) for k in [
                    'gate_bid', 'gate_ask', 'bybit_bid', 'bybit_ask',
                    'mid_gate', 'mid_bybit', 'arb_gate_to_bybit', 'arb_bybit_to_gate',
                    'percent_arb_gate_to_bybit', 'percent_arb_bybit_to_gate',
                    'log_arb_gate_to_bybit', 'log_arb_bybit_to_gate'
                ]}
        return None

    def get_ewm_for_direction(self, pair, direction_key):
        try:
            with self._lock:
                df = self._get_dataframe_for_pair(pair)
                if df is None or len(df) < 2 or direction_key not in df.columns:
                    return None

                now = time.time()
                cutoff = now - self.z_lookback_seconds
                recent_df = df[df['time'] > cutoff]
                if len(recent_df) < 2:
                    return None

                # Проверяем полноту временного охвата
                time_span = recent_df['time'].max() - recent_df['time'].min()
                if time_span < self.z_lookback_seconds * 0.7:
                    return None

                recent_df = recent_df.sort_values('time')
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ewm_value = recent_df[direction_key] \
                        .ewm(halflife=pd.Timedelta(seconds=self.halflife_zscore_seconds),
                             adjust=True,
                             times=pd.to_datetime(recent_df['time'], unit='s')) \
                        .mean().iloc[-1]
                return ewm_value
        except Exception as e:
            self.stats["errors"] += 1
            print(f"[PairHistory] ❌ Ошибка при расчете EWM для {direction_key}: {e}")
            return None

    def get_z_score_for_direction(self, pair, direction_key, current_value):
        """
        Оптимизированная версия расчета Z-score с раздельным кешированием компонентов.
        """
        try:
            # 1) Входные проверки
            if pair is None or direction_key is None or current_value is None:
                return None
            if np.isnan(current_value) or np.isinf(current_value):
                count = self.stats.get("invalid_zscore_inputs", 0) + 1
                self.stats["invalid_zscore_inputs"] = count
                if count % 100 == 0:
                    print(
                        f"[PairHistory] ⚠️ Недопустимое значение для z-score: {pair}/{direction_key}, value={current_value}")
                return None

            now = time.time()

            # 2) Получаем кешированные статистические компоненты
            mean_value = self._get_cached_ewm_mean(pair, direction_key, now)
            std_value = self._get_cached_ewm_std(pair, direction_key, now)

            if mean_value is None or std_value is None:
                return None

            # 3) Быстрый расчет Z-score (без повторных pandas операций)
            if std_value == 0 or np.isnan(std_value) or np.isinf(std_value):
                return None

            result = (current_value - mean_value) / std_value

            # 4) Санити-чек результата
            if np.isnan(result) or np.isinf(result):
                return None
            elif abs(result) > 50:
                self.stats["extreme_zscores"] = self.stats.get("extreme_zscores", 0) + 1
                result = max(-50.0, min(50.0, result))

            return result

        except Exception as e:
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            print(f"[PairHistory] ❌ Ошибка при расчете Z-Score для {pair}/{direction_key}: {type(e).__name__}: {e}")
            return None

    def _get_cached_ewm_mean(self, pair, direction_key, now):
        """Получает EWM среднее с кешированием."""
        cache_key = (pair, direction_key)

        with self._lock:
            # Проверяем кеш
            if cache_key in self._ewm_mean_cache:
                cache_time, cached_mean = self._ewm_mean_cache[cache_key]
                if now - cache_time < self._zscore_components_ttl:
                    return cached_mean

            # Вычисляем EWM среднее
            mean_value = self._calculate_ewm_mean_impl(pair, direction_key, now)

            # Кешируем результат
            self._ewm_mean_cache[cache_key] = (now, mean_value)

            # Ленивая очистка кеша
            if now - self._last_zscore_cache_cleanup > 30.0:
                self._cleanup_zscore_component_caches(now)
                self._last_zscore_cache_cleanup = now

            return mean_value

    def _get_cached_ewm_std(self, pair, direction_key, now):
        """Получает EWM стандартное отклонение с кешированием."""
        cache_key = (pair, direction_key)

        with self._lock:
            # Проверяем кеш
            if cache_key in self._ewm_std_cache:
                cache_time, cached_std = self._ewm_std_cache[cache_key]
                if now - cache_time < self._zscore_components_ttl:
                    return cached_std

            # Вычисляем EWM стандартное отклонение
            std_value = self._calculate_ewm_std_impl(pair, direction_key, now)

            # Кешируем результат
            self._ewm_std_cache[cache_key] = (now, std_value)

            if now - self._last_zscore_cache_cleanup > 30.0:
                self._cleanup_zscore_component_caches(now)
                self._last_zscore_cache_cleanup = now

            return std_value

    def _calculate_ewm_mean_impl(self, pair, direction_key, now):
        """Внутренняя реализация расчета EWM среднего."""
        try:
            df = self._get_dataframe_for_pair(pair)
            if df is None or len(df) < 2 or direction_key not in df.columns:
                return None

            cutoff = now - self.z_lookback_seconds
            recent_df = df[df['time'] > cutoff]
            if len(recent_df) < 2:
                return None

            # Проверяем полноту временного охвата
            time_span = recent_df['time'].max() - recent_df['time'].min()
            if time_span < self.z_lookback_seconds * 0.7:
                return None

            recent_df = recent_df.sort_values('time')
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ewm_mean = recent_df[direction_key] \
                    .ewm(halflife=pd.Timedelta(seconds=self.halflife_zscore_seconds),
                         adjust=True,
                         times=pd.to_datetime(recent_df['time'], unit='s')) \
                    .mean().iloc[-1]

            return ewm_mean

        except Exception as e:
            return None

    def _calculate_ewm_std_impl(self, pair, direction_key, now):
        """Внутренняя реализация расчета EWM стандартного отклонения."""
        try:
            df = self._get_dataframe_for_pair(pair)
            if df is None or len(df) < 2 or direction_key not in df.columns:
                return None

            cutoff = now - self.z_lookback_seconds
            recent_df = df[df['time'] > cutoff]
            if len(recent_df) < 2:
                return None

            # Проверяем полноту временного охвата
            time_span = recent_df['time'].max() - recent_df['time'].min()
            if time_span < self.z_lookback_seconds * 0.7:
                return None

            recent_df = recent_df.sort_values('time')
            var_ewm = recent_df[direction_key] \
                .ewm(halflife=pd.Timedelta(seconds=self.halflife_zscore_seconds),
                     adjust=False,
                     times=pd.to_datetime(recent_df['time'], unit='s')) \
                .var().iloc[-1]

            if var_ewm is None or np.isnan(var_ewm) or var_ewm <= 0:
                return None

            std_dev = float(var_ewm ** 0.5)
            return std_dev

        except Exception as e:
            return None

    def _cleanup_zscore_component_caches(self, now):
        """Очищает кеши статистических компонентов Z-score."""
        try:
            cutoff_time = now - (self._zscore_components_ttl * 2)

            # Очищаем кеш EWM средних
            expired_mean_keys = [
                key for key, (cache_time, _) in self._ewm_mean_cache.items()
                if cache_time < cutoff_time
            ]
            for key in expired_mean_keys:
                del self._ewm_mean_cache[key]

            # Очищаем кеш EWM стандартных отклонений
            expired_std_keys = [
                key for key, (cache_time, _) in self._ewm_std_cache.items()
                if cache_time < cutoff_time
            ]
            for key in expired_std_keys:
                del self._ewm_std_cache[key]

            # Ограничиваем размер кешей
            max_cache_size = 500
            for cache_dict in [self._ewm_mean_cache, self._ewm_std_cache]:
                if len(cache_dict) > max_cache_size:
                    sorted_items = sorted(cache_dict.items(), key=lambda item: item[1][0])
                    items_to_remove = int(len(sorted_items) * 0.2)
                    for key, _ in sorted_items[:items_to_remove]:
                        del cache_dict[key]

            total_expired = len(expired_mean_keys) + len(expired_std_keys)
            if total_expired > 10:
                print(f"[PairHistory] 🧹 Очищены Z-score кеши: удалено {total_expired} записей, "
                      f"осталось mean={len(self._ewm_mean_cache)}, std={len(self._ewm_std_cache)}")

        except Exception as e:
            print(f"[PairHistory] ⚠️ Ошибка при очистке Z-score кешей: {e}")

    def get_std_for_direction(self, pair, direction_key):
        """
        Считает стандартное отклонение логарифмического арбитража по последним z_lookback_seconds.
        Время везде в секундах (time.time()), без datetime/timedelta.
        """
        try:
            now = time.time()

            # 1) Быстрые проверки под локом
            with self._lock:
                if pair not in self.spreads_data or len(self.spreads_data[pair]) < 2:
                    return None

            # 2) Получаем DataFrame и проверяем наличие колонки
            df = self._get_dataframe_for_pair(pair)
            if df is None or direction_key not in df.columns:
                return None

            # 3) Оставляем только записи за последние z_lookback_seconds
            cutoff = now - self.z_lookback_seconds
            recent = df[df['time'] > cutoff]
            if len(recent) < 2:
                return None

            # 4) Проверяем полноту временного охвата (≥70% от окна)
            span = recent['time'].max() - recent['time'].min()
            required = self.z_lookback_seconds * 0.5
            if span < required:
                print(
                    f"[PairHistory] ⚠️ Недостаточный охват для std ({pair}/{direction_key}): "
                    f"{span:.1f}s из {self.z_lookback_seconds:.1f}s")
                return None

            # 5) Расчет вар. через EWM и извлечение std
            var_ewm = recent[direction_key] \
                .ewm(halflife=pd.Timedelta(seconds=self.z_lookback_seconds),
                     adjust=False,
                     times=pd.to_datetime(recent['time'], unit='s')) \
                .var().iloc[-1]
            if var_ewm is None or np.isnan(var_ewm) or var_ewm <= 0:
                return None

            std_dev = float(var_ewm ** 0.5)
            if std_dev == 0 or np.isnan(std_dev) or np.isinf(std_dev):
                return None

            return std_dev

        except Exception as e:
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            print(f"[PairHistory] ❌ Ошибка в get_std_for_direction({direction_key}): {type(e).__name__}: {e}")
            return None

    def get_base_offset(self, pair, direction=None):
        """
        Вычисляет среднее (SMA) базового смещения за последние base_offset_lookback_seconds.
        Если direction задан, использует колонку log_arb_{direction}, иначе mid_gate/mid_bybit.
        Время — числа секунд от time.time().
        ОПТИМИЗАЦИЯ: Добавлено агрессивное кеширование для снижения нагрузки.
        """
        cache_key = (pair, direction)
        now = time.time()

        # 1. Проверяем кеш
        with self._lock:
            if cache_key in self._base_offset_cache:
                cache_time, cached_value = self._base_offset_cache[cache_key]
                if now - cache_time < self._base_offset_cache_ttl:
                    return cached_value
                # Если кеш устарел, удаляем запись
                del self._base_offset_cache[cache_key]

        # 2. Кеш промах - вычисляем значение
        try:
            result = self._calculate_base_offset_impl(pair, direction, now)

            # 3. Сохраняем в кеш (даже если результат None)
            with self._lock:
                self._base_offset_cache[cache_key] = (now, result)

                # 4. Ленивая очистка кеша (каждые 30 секунд)
                if now - getattr(self, '_last_base_offset_cache_cleanup', 0) > 30.0:
                    self._cleanup_base_offset_cache(now)
                    self._last_base_offset_cache_cleanup = now

            return result

        except Exception as e:
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            print(f"[PairHistory] ❌ Ошибка при расчете base_offset для {pair}/{direction}: {type(e).__name__}: {e}")

            # Кешируем None на короткое время, чтобы не спамить ошибками
            with self._lock:
                self._base_offset_cache[cache_key] = (now, None)
            return None

    def _calculate_base_offset_impl(self, pair, direction, now):
        """
        Внутренняя реализация расчета base_offset без кеширования.
        Вынесена в отдельный метод для чистоты кода.
        """
        # Получаем DataFrame для пары
        df = self._get_dataframe_for_pair(pair)
        if df is None or len(df) < 2:
            return None

        # Вычисляем cutoff
        cutoff = now - self.base_offset_lookback_seconds

        if direction:
            # Ветка для заданного направления
            direction_key = f"log_arb_{direction}"
            if direction_key not in df.columns:
                return None
            recent = df[df['time'] > cutoff]
            if len(recent) < 2:
                return None
            span = recent['time'].max() - recent['time'].min()
            if span < self.base_offset_lookback_seconds * 0.7:
                # Уменьшаем частоту логирования предупреждений
                if getattr(self, f'_last_span_warning_{pair}_{direction}', 0) < now - 10.0:
                    print(
                        f"[PairHistory] ⚠️ Недостаточный охват для base_offset ({pair}/{direction}): "
                        f"{span:.1f}s из {self.base_offset_lookback_seconds:.1f}s")
                    setattr(self, f'_last_span_warning_{pair}_{direction}', now)
                return None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return recent[direction_key] \
                    .ewm(halflife=pd.Timedelta(seconds=self.halflife_offset_seconds),
                         adjust=True,
                         times=pd.to_datetime(recent['time'], unit='s')) \
                    .mean().iloc[-1]

        else:
            # Обратная совместимость: mid_gate/mid_bybit
            if 'mid_gate' not in df.columns or 'mid_bybit' not in df.columns:
                return None
            # Вычисляем серию смещений
            offset_series = df['mid_gate'] / df['mid_bybit'] - 1
            recent = df[df['time'] > cutoff]
            if len(recent) < 2:
                return None
            span = recent['time'].max() - recent['time'].min()
            if span < self.base_offset_lookback_seconds * 0.7:
                # Уменьшаем частоту логирования предупреждений
                if getattr(self, f'_last_span_warning_{pair}_legacy', 0) < now - 10.0:
                    print(
                        f"[PairHistory] ⚠️ Недостаточный охват для base_offset ({pair}): "
                        f"{span:.1f}s из {self.base_offset_lookback_seconds:.1f}s")
                    setattr(self, f'_last_span_warning_{pair}_legacy', now)
                return None
            offset_recent = offset_series.loc[recent.index]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return offset_recent \
                    .ewm(halflife=pd.Timedelta(seconds=self.halflife_offset_seconds),
                         adjust=True,
                         times=pd.to_datetime(recent['time'], unit='s')) \
                    .mean().iloc[-1]

    def _cleanup_base_offset_cache(self, now):
        """
        Очищает устаревшие записи в кеше base_offset.
        Вызывается периодически для предотвращения утечки памяти.
        """
        try:
            # Удаляем записи старше 2×TTL
            cutoff_time = now - (self._base_offset_cache_ttl * 2)
            expired_keys = [
                key for key, (cache_time, _) in self._base_offset_cache.items()
                if cache_time < cutoff_time
            ]

            for key in expired_keys:
                del self._base_offset_cache[key]

            # Ограничиваем общий размер кеша (защита от утечки памяти)
            max_cache_size = 500  # Разумный лимит для количества пар
            if len(self._base_offset_cache) > max_cache_size:
                # Удаляем самые старые записи
                sorted_items = sorted(
                    self._base_offset_cache.items(),
                    key=lambda item: item[1][0]  # Сортируем по времени кеширования
                )
                # Удаляем 20% самых старых записей
                items_to_remove = int(len(sorted_items) * 0.2)
                for key, _ in sorted_items[:items_to_remove]:
                    del self._base_offset_cache[key]

            if expired_keys or len(self._base_offset_cache) > max_cache_size:
                print(f"[PairHistory] 🧹 Очищен base_offset кеш: удалено {len(expired_keys)} устаревших записей, "
                      f"осталось {len(self._base_offset_cache)} записей")

        except Exception as e:
            print(f"[PairHistory] ⚠️ Ошибка при очистке base_offset кеша: {e}")

    def get_mid_price(self, pair, exchange):
        with self._lock:
            last = self.get_last(pair, exchange)
            if last:
                return (last['bid'] + last['ask']) / 2
        return None

    def get_snapshot(self, pair):
        with self._lock:
            snapshot = {}
            for exch in ('gate', 'bybit'):
                last = self.get_last(pair, exch)
                if last is not None:
                    snapshot[exch] = {
                        'ask': last.get('ask'),
                        'bid': last.get('bid'),
                        'timestamp': last.get('time')
                    }
            return snapshot

    def get_stats(self):
        with self._lock:
            pairs_count = len(self.exchange_data)
            exchanges_count = sum(len(exs) for exs in self.exchange_data.values())
            records_count = sum(len(data) for exs in self.exchange_data.values() for data in exs.values())
            spreads_pairs_count = len(self.spreads_data)
            spreads_records_count = sum(len(data) for data in self.spreads_data.values())
            df_cache_size = len(self._df_cache)
            spread_cache_size = len(self._spread_cache)

            # ✅ ИСПРАВИТЬ: заменить старые кеши на новые
            ewm_mean_cache_size = len(self._ewm_mean_cache)
            ewm_std_cache_size = len(self._ewm_std_cache)
            base_offset_cache_size = len(self._base_offset_cache)

        return {
            **self.stats,
            "pairs_count": pairs_count,
            "exchanges_count": exchanges_count,
            "records_count": records_count,
            "spreads_pairs_count": spreads_pairs_count,
            "spreads_records_count": spreads_records_count,
            "df_cache_size": df_cache_size,
            "spread_cache_size": spread_cache_size,
            "ewm_mean_cache_size": ewm_mean_cache_size,  # ✅ НОВОЕ
            "ewm_std_cache_size": ewm_std_cache_size,  # ✅ НОВОЕ
            "base_offset_cache_size": base_offset_cache_size,  # ✅ НОВОЕ
            "total_cache_entries": df_cache_size + spread_cache_size + ewm_mean_cache_size + ewm_std_cache_size + base_offset_cache_size,

            # Единообразно в секундах
            "current_time": time.time(),
            "max_age_seconds": self.max_age_seconds,
            "cleanup_interval_seconds": self.cleanup_interval_seconds,
            "raw_spread_lookback_seconds": self.raw_spread_lookback_seconds,
            "z_lookback_seconds": self.z_lookback_seconds,
            "median_min_history_seconds": self.median_min_history_seconds,
            "base_offset_lookback_seconds": self.base_offset_lookback_seconds,
        }



    def get_arb_debug_info(self, pair):
        arb_data = self.get_current_arb_data(pair)
        if not arb_data:
            return {"status": "no_data_available"}

        base_gate_to_bybit = self.get_base_offset(pair, 'gate_to_bybit')
        base_bybit_to_gate = self.get_base_offset(pair, 'bybit_to_gate')

        z_gate_to_bybit = self.get_z_score_for_direction(
            pair, 'log_arb_gate_to_bybit', arb_data.get('log_arb_gate_to_bybit'))
        z_bybit_to_gate = self.get_z_score_for_direction(
            pair, 'log_arb_bybit_to_gate', arb_data.get('log_arb_bybit_to_gate'))

        std_gate_to_bybit = self.get_std_for_direction(pair, 'log_arb_gate_to_bybit')
        std_bybit_to_gate = self.get_std_for_direction(pair, 'log_arb_bybit_to_gate')

        return {
            "status": "ok",
            "timestamp": time.time(),
            "raw_prices": {
                "gate_bid": arb_data.get('gate_bid'),
                "gate_ask": arb_data.get('gate_ask'),
                "bybit_bid": arb_data.get('bybit_bid'),
                "bybit_ask": arb_data.get('bybit_ask')
            },
            "mid_prices": {
                "gate": arb_data.get('mid_gate'),
                "bybit": arb_data.get('mid_bybit')
            },
            "arbitrage": {
                "gate_to_bybit": {
                    "absolute": arb_data.get('arb_gate_to_bybit'),
                    "percent": arb_data.get('percent_arb_gate_to_bybit'),
                    "log": arb_data.get('log_arb_gate_to_bybit'),
                    "base_offset": base_gate_to_bybit,
                    "z_score": z_gate_to_bybit,
                    "std_dev": std_gate_to_bybit
                },
                "bybit_to_gate": {
                    "absolute": arb_data.get('arb_bybit_to_gate'),
                    "percent": arb_data.get('percent_arb_bybit_to_gate'),
                    "log": arb_data.get('log_arb_bybit_to_gate'),
                    "base_offset": base_bybit_to_gate,
                    "z_score": z_bybit_to_gate,
                    "std_dev": std_bybit_to_gate
                }
            }
        }

    def _get_dataframe_for_pair(self, pair):
        """
        Возвращает pandas.DataFrame для spreads_data[pair], кэшируя результат на self._df_cache_ttl секунд.
        Временные метки — числа секунд от time.time().
        """
        now = time.time()
        with self._lock:
            # 1) Попытка взять из кэша
            if pair in self._df_cache:
                cache_time, df = self._df_cache[pair]
                if now - cache_time < self._df_cache_ttl:
                    return df

            # 2) Если данных нет — возвращаем None
            if pair not in self.spreads_data or not self.spreads_data[pair]:
                return None

            # 3) Строим DataFrame из spreads_data и кешируем
            data_list = list(self.spreads_data[pair])  # каждый элемент record['time'] — float
            df = pd.DataFrame(data_list)
            df = df.sort_values('time')
            self._df_cache[pair] = (now, df)
            return df