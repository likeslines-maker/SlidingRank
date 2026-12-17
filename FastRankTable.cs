namespace SlidingRank.Core
{
    public class FastRankTable<TValue>
    {
        private readonly TValue[] _table;
        private readonly Func<int, TValue> _generator;
        private readonly bool[] _initialized; // ПАТЧ 2: добавлен массив флагов
        private bool _precomputed;

        public int Base => _table.Length;
        public bool IsPrecomputed => _precomputed;

        public FastRankTable(int @base, Func<int, TValue> generator)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));

            _table = new TValue[@base];
            _generator = generator ?? throw new ArgumentNullException(nameof(generator));
            _initialized = new bool[@base]; // ПАТЧ 2: инициализация массива флагов
            _precomputed = false;
        }

        public void Precompute()
        {
            for (int i = 0; i < _table.Length; i++)
            {
                _table[i] = _generator(i);
                _initialized[i] = true; // ПАТЧ 2: устанавливаем флаг
            }
            _precomputed = true;
        }

        public TValue Get(int value)
        {
            // ПАТЧ 2: исправленная логика с проверкой флагов
            if (value < 0 || value >= _table.Length)
                throw new IndexOutOfRangeException($"Value {value} out of range [0, {_table.Length})");

            if (!_precomputed && !_initialized[value])
            {
                _table[value] = _generator(value);
                _initialized[value] = true;
            }

            return _table[value];
        }

        public void Set(int value, TValue item)
        {
            if (value >= 0 && value < _table.Length)
            {
                _table[value] = item;
                _initialized[value] = true; // ПАТЧ 2: устанавливаем флаг при ручном добавлении
            }
        }

        public TValue this[int index]
        {
            get => Get(index);
            set => Set(index, value);
        }
    }
}