using System;
using System.Runtime.CompilerServices;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Табличные степени (pow10/pow2) для int/long/ulong.
    /// Принцип:finite-domain lookup.
    /// </summary>
    public static class PowTables
    {
        // 10^0..10^9 fits in int
        private static readonly int[] _pow10Int =
        {
 1,
 10,
 100,
 1_000,
 10_000,
 100_000,
 1_000_000,
 10_000_000,
 100_000_000,
 1_000_000_000
 };

        // 10^0..10^18 fits in long
        private static readonly long[] _pow10Long =
        {
 1L,
 10L,
 100L,
 1_000L,
 10_000L,
 100_000L,
 1_000_000L,
 10_000_000L,
 100_000_000L,
 1_000_000_000L,
 10_000_000_000L,
 100_000_000_000L,
 1_000_000_000_000L,
 10_000_000_000_000L,
 100_000_000_000_000L,
 1_000_000_000_000_000L,
 10_000_000_000_000_000L,
 100_000_000_000_000_000L,
 1_000_000_000_000_000_000L
 };

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Pow10Int(int exp)
        {
            if ((uint)exp >= (uint)_pow10Int.Length)
                throw new ArgumentOutOfRangeException(nameof(exp), "Pow10Int supports exp 0..9");
            return _pow10Int[exp];
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static long Pow10Long(int exp)
        {
            if ((uint)exp >= (uint)_pow10Long.Length)
                throw new ArgumentOutOfRangeException(nameof(exp), "Pow10Long supports exp 0..18");
            return _pow10Long[exp];
        }

        /// <summary>
        /// 2^exp for exp 0..62 (63 would overflow signed long in many uses).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static long Pow2Long(int exp)
        {
            if (exp < 0 || exp > 62) throw new ArgumentOutOfRangeException(nameof(exp));
            return 1L << exp;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ulong Pow2Ulong(int exp)
        {
            if (exp < 0 || exp > 63) throw new ArgumentOutOfRangeException(nameof(exp));
            return 1UL << exp;
        }
    }
}
