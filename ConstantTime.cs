using System;

namespace SlidingRank.Crypto
{
    /// <summary>
    /// Константно-временные сравнения (минимальная крипто-гигиена).
    /// </summary>
    public static class ConstantTime
    {
        /// <summary>
        /// Сравнение без раннего выхода (по длине всё равно различимо).
        /// </summary>
        public static bool Equals(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
        {
            if (a.Length != b.Length) return false;

            int diff = 0;
            for (int i = 0; i < a.Length; i++)
                diff |= a[i] ^ b[i];

            return diff == 0;
        }
    }
}
