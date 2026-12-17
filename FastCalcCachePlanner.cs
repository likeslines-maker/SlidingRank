using System;

namespace SlidingRank.FastCalc
{
    public readonly record struct FastCalcCachePlan(
    int QuantBitsPerVar,
    int CacheCapacityPow2,
    long EstimatedBytes);

    public static class FastCalcCachePlanner
    {
        /// <summary>
        /// Heuristic автоподбор:
        /// - больше hit-rate -> больше бит (точнее),меньше коллизий
        /// - больше varCount -> меньше бит (иначе ключи почти уникальны)
        /// - capacity выбирается под memoryBytes
        /// </summary>
        public static FastCalcCachePlan Suggest(long memoryBytes, int varCount, double expectedHitRate)
        {
            if (memoryBytes <= 0) throw new ArgumentOutOfRangeException(nameof(memoryBytes));
            if (varCount <= 0) throw new ArgumentOutOfRangeException(nameof(varCount));
            if (expectedHitRate < 0) expectedHitRate = 0;
            if (expectedHitRate > 1) expectedHitRate = 1;

            // bytes/entry approximation for QuantizedCache:
            // keys(8) + values(8) + states(1) + padding/overhead ~ 24
            const int bytesPerEntry = 24;

            long maxEntries = memoryBytes / bytesPerEntry;
            if (maxEntries < 1024) maxEntries = 1024;
            if (maxEntries > int.MaxValue) maxEntries = int.MaxValue;

            int cap = NextPow2((int)maxEntries);

            // bits baseline by hit-rate
            int bits =
            expectedHitRate >= 0.60 ? 14 :
            expectedHitRate >= 0.30 ? 13 :
            expectedHitRate >= 0.15 ? 12 :
            expectedHitRate >= 0.07 ? 11 :
            10;

            // adjust for var count (more vars -> fewer bits)
            // for 4 vars:0,for 8 vars:-1,for 16 vars:-2,...
            int adjust = (int)Math.Log2(Math.Max(1, varCount)) - 2;
            bits -= Math.Max(0, adjust);

            if (bits < 8) bits = 8;
            if (bits > 16) bits = 16;

            long estBytes = (long)cap * bytesPerEntry;
            return new FastCalcCachePlan(bits, cap, estBytes);
        }

        private static int NextPow2(int x)
        {
            if (x <= 1) return 1;
            uint v = (uint)x;
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            v++;
            int r = (int)v;
            return r < 1024 ? 1024 : r;
        }
    }
}
