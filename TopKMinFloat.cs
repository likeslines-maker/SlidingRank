using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Top-K минимальных float (например dist^2). Без аллокаций.
    /// Для небольшого K (<=64) обычно быстрее/проще,чем heap.
    /// </summary>
    public sealed class TopKMinFloat
    {
        private readonly int[] _idx;
        private readonly float[] _val;
        private int _count;

        public int K => _idx.Length;
        public int Count => _count;

        public TopKMinFloat(int k)
        {
            if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
            _idx = new int[k];
            _val = new float[k];
        }

        public void Clear() => _count = 0;

        public void Add(int index, float value)
        {
            if (_count < K)
            {
                _idx[_count] = index;
                _val[_count] = value;
                _count++;
                return;
            }

            // find worst (max)
            int worst = 0;
            float worstV = _val[0];
            for (int i = 1; i < K; i++)
            {
                float v = _val[i];
                if (v > worstV) { worstV = v; worst = i; }
            }

            if (value < worstV)
            {
                _idx[worst] = index;
                _val[worst] = value;
            }
        }

        public void CopyTo(Span<int> indices, Span<float> values)
        {
            int n = Math.Min(_count, Math.Min(indices.Length, values.Length));
            for (int i = 0; i < n; i++)
            {
                indices[i] = _idx[i];
                values[i] = _val[i];
            }
        }

        public int ArgMinIndex()
        {
            if (_count == 0) return -1;
            int best = 0;
            float bestV = _val[0];
            for (int i = 1; i < _count; i++)
            {
                if (_val[i] < bestV) { bestV = _val[i]; best = i; }
            }
            return _idx[best];
        }
    }
}
