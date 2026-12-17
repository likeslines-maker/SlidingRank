using System.Collections.Concurrent;

namespace SlidingRank.Core
{
    public class RankTable<TKey, TValue> where TKey : notnull
    {
        private readonly ConcurrentDictionary<TKey, TValue> _table;
        private readonly int _base;
        private readonly Func<int, TValue> _generator;
        private readonly Func<int, TKey> _keyCreator;

        public int Base => _base;
        public long Count => _table.Count;
        public bool IsPrecomputed => _table.Count >= _base;

        public RankTable(int @base, Func<int, TValue> generator, Func<int, TKey>? keyCreator = null)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));

            _base = @base;
            _generator = generator ?? throw new ArgumentNullException(nameof(generator));
            _table = new ConcurrentDictionary<TKey, TValue>();
            _keyCreator = keyCreator ?? DefaultKeyCreator;
        }

        private TKey DefaultKeyCreator(int value)
        {
            if (typeof(TKey) == typeof(int))
                return (TKey)(object)value;
            if (typeof(TKey) == typeof(string))
                return (TKey)(object)value.ToString();
            if (typeof(TKey) == typeof(long))
                return (TKey)(object)(long)value;
            if (typeof(TKey) == typeof(byte))
                return (TKey)(object)(byte)value;

            throw new InvalidOperationException($"Default key creator not supported for type {typeof(TKey)}");
        }

        public void Precompute()
        {
            Precompute(0, _base - 1);
        }

        public void Precompute(int start, int end)
        {
            Parallel.For(start, end + 1, i =>
            {
                var key = _keyCreator(i);
                var value = _generator(i);
                _table[key] = value;
            });
        }

        public TValue GetOrCompute(TKey key, Func<TKey, TValue> compute)
        {
            return _table.GetOrAdd(key, compute);
        }

        public bool TryGetValue(TKey key, out TValue value)
        {
            return _table.TryGetValue(key, out value);
        }

        public TValue Get(int value)
        {
            var key = _keyCreator(value);
            return _table.GetOrAdd(key, k => _generator(value));
        }

        public TValue Get(TKey key)
        {
            if (_table.TryGetValue(key, out var value))
                return value;

            // Пытаемся преобразовать ключ в int
            if (TryConvertKeyToInt(key, out int intValue))
            {
                return Get(intValue);
            }

            throw new KeyNotFoundException($"Key not found and cannot be converted to int: {key}");
        }

        private bool TryConvertKeyToInt(TKey key, out int value)
        {
            value = 0;

            if (key is int i)
            {
                value = i;
                return true;
            }
            if (key is string s && int.TryParse(s, out int parsed))
            {
                value = parsed;
                return true;
            }
            if (key is long l && l >= int.MinValue && l <= int.MaxValue)
            {
                value = (int)l;
                return true;
            }

            return false;
        }

        public void Set(TKey key, TValue value)
        {
            _table[key] = value;
        }

        public void Set(int value, TValue item)
        {
            var key = _keyCreator(value);
            _table[key] = item;
        }

        public void Clear()
        {
            _table.Clear();
        }

        public Dictionary<TKey, TValue> GetCacheSnapshot()
        {
            return new Dictionary<TKey, TValue>(_table);
        }

        public IEnumerable<KeyValuePair<TKey, TValue>> GetAllEntries()
        {
            return _table;
        }

        public bool ContainsKey(TKey key)
        {
            return _table.ContainsKey(key);
        }

        public bool ContainsValue(int value)
        {
            var key = _keyCreator(value);
            return _table.ContainsKey(key);
        }

        public void Remove(TKey key)
        {
            _table.TryRemove(key, out _);
        }

        public void Remove(int value)
        {
            var key = _keyCreator(value);
            _table.TryRemove(key, out _);
        }

        public TValue this[TKey key]
        {
            get => Get(key);
            set => Set(key, value);
        }

        public TValue this[int index]
        {
            get => Get(index);
            set => Set(index, value);
        }
    }
}