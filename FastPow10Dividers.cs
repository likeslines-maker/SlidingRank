using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Готовые делители для 10^k (base-10 блоки).
    /// Полезно для форматирования/разбиения/числовых блоков.
    /// </summary>
    public static class FastPow10Dividers
    {
        // 10^0..10^9 для int
        private static readonly FastDivisorI32[] _div10Int =
        {
 new FastDivisorI32(1),
 new FastDivisorI32(10),
 new FastDivisorI32(100),
 new FastDivisorI32(1_000),
 new FastDivisorI32(10_000),
 new FastDivisorI32(100_000),
 new FastDivisorI32(1_000_000),
 new FastDivisorI32(10_000_000),
 new FastDivisorI32(100_000_000),
 new FastDivisorI32(1_000_000_000)
 };

        // 10^0..10^18 для long
        private static readonly FastDivisorI64[] _div10Long =
        {
 new FastDivisorI64(1L),
 new FastDivisorI64(10L),
 new FastDivisorI64(100L),
 new FastDivisorI64(1_000L),
 new FastDivisorI64(10_000L),
 new FastDivisorI64(100_000L),
 new FastDivisorI64(1_000_000L),
 new FastDivisorI64(10_000_000L),
 new FastDivisorI64(100_000_000L),
 new FastDivisorI64(1_000_000_000L),
 new FastDivisorI64(10_000_000_000L),
 new FastDivisorI64(100_000_000_000L),
 new FastDivisorI64(1_000_000_000_000L),
 new FastDivisorI64(10_000_000_000_000L),
 new FastDivisorI64(100_000_000_000_000L),
 new FastDivisorI64(1_000_000_000_000_000L),
 new FastDivisorI64(10_000_000_000_000_000L),
 new FastDivisorI64(100_000_000_000_000_000L),
 new FastDivisorI64(1_000_000_000_000_000_000L)
 };

        public static FastDivisorI32 Div10Int(int exp)
        {
            if ((uint)exp >= (uint)_div10Int.Length)
                throw new ArgumentOutOfRangeException(nameof(exp), "Supported exp 0..9");
            return _div10Int[exp];
        }

        public static FastDivisorI64 Div10Long(int exp)
        {
            if ((uint)exp >= (uint)_div10Long.Length)
                throw new ArgumentOutOfRangeException(nameof(exp), "Supported exp 0..18");
            return _div10Long[exp];
        }
    }
}
