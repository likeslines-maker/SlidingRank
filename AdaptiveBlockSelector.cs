// ================== PATCH 2 ==================
// Class: AdaptiveBlockSelector
// Purpose: cache pressure + op cost aware block selection
// =============================================

using System;

namespace SlidingRank.FastOps
{
    public static class AdaptiveBlockSelector
    {
        public static int SelectBlockSize(
            ReadOnlySpan<int> numbers,
            int @base,
            int maxTableSize = 1_000_000,
            int minBlock = 2,
            int maxBlock = 6,
            int cacheL1Bytes = 64 * 1024,
            int cacheL2Bytes = 512 * 1024,
            int cacheL3Bytes = 8 * 1024 * 1024,
            double l1Penalty = 0.15,
            double l2Penalty = 0.25,
            double l3Penalty = 0.35)
        {
            if (numbers.Length == 0)
                return minBlock;

            int[] histogram = new int[16];

            for (int i = 0; i < numbers.Length; i++)
            {
                int len = DigitCount(numbers[i], @base);
                histogram[Math.Min(len, histogram.Length - 1)]++;
            }

            int bestBlock = minBlock;
            double bestCost = double.MaxValue;

            for (int block = minBlock; block <= maxBlock; block++)
            {
                int tableSize = 1;
                for (int i = 0; i < block; i++)
                    tableSize *= @base;

                if (tableSize > maxTableSize)
                    continue;

                long tableBytes = (long)tableSize * sizeof(int);
                double penalty = 1.0;

                if (tableBytes > cacheL1Bytes)
                    penalty += l1Penalty *
                               Math.Log(tableBytes / (double)cacheL1Bytes, 2);

                if (tableBytes > cacheL2Bytes)
                    penalty += l2Penalty *
                               Math.Log(tableBytes / (double)cacheL2Bytes, 2);

                if (tableBytes > cacheL3Bytes)
                    penalty += l3Penalty *
                               Math.Log(tableBytes / (double)cacheL3Bytes, 2);

                double opPenalty = 1.0 + 0.05 * block;

                double cost = 0.0;

                for (int len = 1; len < histogram.Length; len++)
                {
                    int count = histogram[len];
                    if (count == 0)
                        continue;

                    int iterations = (len + block - 1) / block;
                    cost += iterations * count;
                    cost += iterations * count * opPenalty;
                }

                cost *= penalty;

                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestBlock = block;
                }
            }

            return bestBlock;
        }

        private static int DigitCount(int value, int @base)
        {
            if (value == 0)
                return 1;

            int v = Math.Abs(value);
            int count = 0;

            while (v > 0)
            {
                v /= @base;
                count++;
            }

            return count;
        }
    }
}
