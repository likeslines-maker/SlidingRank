using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Плотное хранилище эмбеддингов:Data хранит N*Dim float подряд.
    /// Это базовый формат для массового поиска (кэш-френдли).
    /// </summary>
    public readonly struct EmbeddingMatrix
    {
        public readonly float[] Data;
        public readonly int Count;
        public readonly int Dim;

        public EmbeddingMatrix(float[] data, int count, int dim)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
            if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
            if (data.Length < count  * dim) throw new ArgumentException("data.Length < countdim");

            Data = data;
            Count = count;
            Dim = dim;
        }

        public ReadOnlySpan<float> Row(int index)
        {
            if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
            return Data.AsSpan(index * Dim, Dim);
        }

        public Span<float> RowMutable(int index)
        {
            if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
            return Data.AsSpan(index * Dim, Dim);
        }
    }
}
