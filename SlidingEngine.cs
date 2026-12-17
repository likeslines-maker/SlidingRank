using System.Collections.Concurrent;

namespace SlidingRank.Core
{
    public class SlidingEngine<TInput, TOutput> where TInput : notnull
    {
        private readonly IRankDecomposer<TInput> _decomposer;
        private readonly RankTable<int, TOutput> _baseTable;
        private readonly Func<IEnumerable<TOutput>, TOutput> _combiner;
        private readonly ConcurrentDictionary<TInput, TOutput> _cache;
        private readonly Func<int, TOutput> _baseValueComputer;

        public SlidingEngine(
            IRankDecomposer<TInput> decomposer,
            RankTable<int, TOutput> baseTable,
            Func<IEnumerable<TOutput>, TOutput> combiner,
            Func<int, TOutput>? baseValueComputer = null)
        {
            _decomposer = decomposer ?? throw new ArgumentNullException(nameof(decomposer));
            _baseTable = baseTable ?? throw new ArgumentNullException(nameof(baseTable));
            _combiner = combiner ?? throw new ArgumentNullException(nameof(combiner));
            _cache = new ConcurrentDictionary<TInput, TOutput>();
            _baseValueComputer = baseValueComputer ?? DefaultBaseValueComputer;
        }

        private TOutput DefaultBaseValueComputer(int value)
        {
            // По умолчанию возвращаем значение из таблицы
            return _baseTable.Get(value);
        }

        public TOutput Evaluate(TInput input)
        {
            // Проверяем кэш
            if (_cache.TryGetValue(input, out var cached))
                return cached;

            // Разбиваем на блоки рангов
            var blocks = _decomposer.Decompose(input).ToList();

            // Получаем значения для каждого блока
            var values = new List<TOutput>(blocks.Count);
            foreach (var block in blocks)
            {
                if (!_baseTable.TryGetValue(block.Value, out var blockValue))
                {
                    // Вычисляем значение для базового блока
                    blockValue = _baseValueComputer(block.Value);
                    _baseTable.Set(CreateKeyForTable<int>(block.Value), blockValue);
                }
                values.Add(blockValue);
            }

            // Комбинируем результаты
            var result = _combiner(values);

            // Кэшируем
            _cache[input] = result;

            return result;
        }
        private TKey CreateKeyForTable<TKey>(int value) where TKey : notnull
        {
            return CreateKey<TKey>(value);
        }

        public TOutput EvaluateWithSliding(TInput input, int maxDepth = 100)
        {
            return EvaluateRecursive(input, 0, maxDepth);
        }

        private TOutput EvaluateRecursive(TInput input, int depth, int maxDepth)
        {
            if (depth > maxDepth)
                return ComputeDirectly(input);

            if (_cache.TryGetValue(input, out var cached))
                return cached;

            // Пытаемся разбить на части
            if (TrySplit(input, out var parts))
            {
                var partValues = parts.Select(p => EvaluateRecursive(p, depth + 1, maxDepth));
                var result = _combiner(partValues);
                _cache[input] = result;
                return result;
            }

            // Не можем разбить - вычисляем напрямую
            var direct = ComputeDirectly(input);
            _cache[input] = direct;
            return direct;
        }

        private bool TrySplit(TInput input, out IEnumerable<TInput> parts)
        {
            // Базовая реализация: для чисел пытаемся разбить на цифры
            if (typeof(TInput) == typeof(int) || typeof(TInput) == typeof(long))
            {
                try
                {
                    dynamic value = input;
                    var digits = new List<TInput>();

                    if (value == 0)
                    {
                        digits.Add((TInput)(object)0);
                    }
                    else
                    {
                        while (value > 0)
                        {
                            int digit = (int)(value % 10);
                            digits.Add((TInput)(object)digit);
                            value /= 10;
                        }
                    }

                    parts = digits;
                    return true;
                }
                catch
                {
                    // Если не получилось - возвращаем false
                }
            }

            parts = Enumerable.Empty<TInput>();
            return false;
        }

        private TOutput ComputeDirectly(TInput input)
        {
            // Для простых типов пытаемся вычислить напрямую
            if (typeof(TOutput) == typeof(int) && typeof(TInput) == typeof(int))
            {
                // Пример: сумма квадратов цифр
                int n = (int)(object)input;
                int sum = 0;
                while (n > 0)
                {
                    int digit = n % 10;
                    sum += digit * digit;
                    n /= 10;
                }
                return (TOutput)(object)sum;
            }

            // Если не можем вычислить напрямую, используем стандартную логику
            return Evaluate(input);
        }

        private TKey CreateKey<TKey>(int value) where TKey : notnull
        {
            if (typeof(TKey) == typeof(int))
                return (TKey)(object)value;
            if (typeof(TKey) == typeof(string))
                return (TKey)(object)value.ToString();
            if (typeof(TKey) == typeof(long))
                return (TKey)(object)(long)value;

            throw new InvalidOperationException($"Cannot create key of type {typeof(TKey)} from int value");
        }

        public void ClearCache()
        {
            _cache.Clear();
        }

        public Dictionary<TInput, TOutput> GetCacheSnapshot()
        {
            return new Dictionary<TInput, TOutput>(_cache);
        }

        public int CacheSize => _cache.Count;

        public IEnumerable<TInput> CachedInputs => _cache.Keys;

        public void WarmupCache(IEnumerable<TInput> inputs)
        {
            Parallel.ForEach(inputs, input => Evaluate(input));
        }

        public void WarmupCacheRange(int start, int end)
        {
            if (typeof(TInput) == typeof(int))
            {
                Parallel.For(start, end, i => Evaluate((TInput)(object)i));
            }
        }
    }
}