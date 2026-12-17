namespace SlidingRank.Core
{
    public class RankArray<T>
    {
        private readonly T[] _data;

        public int Base => _data.Length;
        public int Count => _data.Length;

        public RankArray(int @base, Func<int, T> generator)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));

            _data = new T[@base];
            for (int i = 0; i < @base; i++)
            {
                _data[i] = generator(i);
            }
        }

        public T Get(int index)
        {
            if (index < 0 || index >= _data.Length)
                throw new IndexOutOfRangeException($"Index {index} out of range [0, {_data.Length})");

            return _data[index];
        }

        public T this[int index] => Get(index);

        public void Set(int index, T value)
        {
            if (index < 0 || index >= _data.Length)
                throw new IndexOutOfRangeException($"Index {index} out of range [0, {_data.Length})");

            _data[index] = value;
        }

        public bool TryGet(int index, out T value)
        {
            if (index >= 0 && index < _data.Length)
            {
                value = _data[index];
                return true;
            }

            value = default!;
            return false;
        }

        public IEnumerable<T> GetAll()
        {
            return _data;
        }
    }
}