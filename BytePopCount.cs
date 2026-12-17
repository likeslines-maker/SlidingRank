using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Быстрый popcount по byte-данным через таблицу 256.
    /// </summary>
    public static class BytePopCount
    {
        /// <summary>Сумма popcount по всем байтам.</summary>
        public static int Sum(ReadOnlySpan<byte> data)
        {
            var table = ByteLookupTables.PopCount256;
            int sum = 0;

            // небольшое разворачивание
            int i = 0;
            int n = data.Length;

            for (; i + 8 <= n; i += 8)
            {
                sum += table[data[i + 0]];
                sum += table[data[i + 1]];
                sum += table[data[i + 2]];
                sum += table[data[i + 3]];
                sum += table[data[i + 4]];
                sum += table[data[i + 5]];
                sum += table[data[i + 6]];
                sum += table[data[i + 7]];
            }

            for (; i < n; i++)
                sum += table[data[i]];

            return sum;
        }

        /// <summary>Popcount для одного байта.</summary>
        public static int PopCount(byte x) => ByteLookupTables.PopCount256[x];
    }
}
