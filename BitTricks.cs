using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Часто используемые битовые трюки поверх BitOperations.
    /// Быстро,детерминированно,без аллокаций.
    /// </summary>
    public static class BitTricks
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool IsPowerOfTwo(uint x) => x != 0 && (x & (x - 1)) == 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool IsPowerOfTwo(ulong x) => x != 0 && (x & (x - 1)) == 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int PopCount(uint x) => BitOperations.PopCount(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int PopCount(ulong x) => BitOperations.PopCount(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int LeadingZeroCount(uint x) => BitOperations.LeadingZeroCount(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int LeadingZeroCount(ulong x) => BitOperations.LeadingZeroCount(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int TrailingZeroCount(uint x) => BitOperations.TrailingZeroCount(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int TrailingZeroCount(ulong x) => BitOperations.TrailingZeroCount(x);

        /// <summary>Округлить вверх до степени двойки. Для x=0 -> 1.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static uint RoundUpToPowerOfTwo(uint x)
        {
            if (x <= 1) return 1;
            return (uint)BitOperations.RoundUpToPowerOf2(x);
        }

        /// <summary>Округлить вверх до степени двойки. Для x=0 -> 1.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ulong RoundUpToPowerOfTwo(ulong x)
        {
            if (x <= 1) return 1;
            return BitOperations.RoundUpToPowerOf2(x);
        }

        /// <summary>Выравнивание вверх по степени двойки (alignment must be power of two).</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int AlignUp(int value, int alignment)
        {
            if (alignment <= 0) throw new ArgumentOutOfRangeException(nameof(alignment));
            if (!IsPowerOfTwo((uint)alignment)) throw new ArgumentException("alignment must be power of two.");
            return (value + (alignment - 1)) & ~(alignment - 1);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static long AlignUp(long value, long alignment)
        {
            if (alignment <= 0) throw new ArgumentOutOfRangeException(nameof(alignment));
            if (!IsPowerOfTwo((ulong)alignment)) throw new ArgumentException("alignment must be power of two.");
            return (value + (alignment - 1)) & ~(alignment - 1);
        }
    }
}
