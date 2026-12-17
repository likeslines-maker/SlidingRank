// ================== PATCH 3.1 ==================
// Class: SimdAccumulate
// Purpose: AVX2 accelerated accumulation
// ===============================================

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SlidingRank.FastOps
{

    public static class SimdDistance
    {
        public static int SumSquared(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
        {
            int len = a.Length;
            int simd = Vector<int>.Count;

            Vector<int> acc = Vector<int>.Zero;
            int i = 0;

            for (; i <= len - simd; i += simd)
            {
                var va = new Vector<int>(a.Slice(i, simd));
                var vb = new Vector<int>(b.Slice(i, simd));
                var diff = va - vb;
                acc += diff * diff;
            }

            int sum = 0;
            for (int k = 0; k < simd; k++)
                sum += acc[k];

            for (; i < len; i++)
            {
                int d = a[i] - b[i];
                sum += d * d;
            }

            return sum;
        }
    }

    public static class SimdAccumulate
    {
        public static int Sum(ReadOnlySpan<int> values)
        {
            if (values.Length == 0)
                return 0;

            if (Avx2.IsSupported &&
                values.Length >= Vector256<int>.Count * 2)
            {
                return SumAvx2(values);
            }

            int simdWidth = Vector<int>.Count;

            if (values.Length < simdWidth * 2)
            {
                int s = 0;
                for (int i = 0; i < values.Length; i++)
                    s += values[i];
                return s;
            }

            Vector<int> acc = Vector<int>.Zero;
            int index = 0;

            for (; index <= values.Length - simdWidth; index += simdWidth)
                acc += new Vector<int>(values.Slice(index, simdWidth));

            int sum = 0;
            for (int i = 0; i < simdWidth; i++)
                sum += acc[i];

            for (; index < values.Length; index++)
                sum += values[index];

            return sum;
        }

        private static int SumAvx2(ReadOnlySpan<int> values)
        {
            int len = values.Length;
            int step = Vector256<int>.Count;
            int i = 0;

            var acc = Vector256<int>.Zero;
            ref int r0 = ref MemoryMarshal.GetReference(values);

            for (; i <= len - step; i += step)
            {
                var v = Vector256.LoadUnsafe(ref r0, (nuint)i);
                acc = Avx2.Add(acc, v);
            }

            Span<int> tmp = stackalloc int[8];
            Unsafe.WriteUnaligned(
                ref MemoryMarshal.GetReference(
                    MemoryMarshal.AsBytes(tmp)),
                acc);

            int sum = 0;
            for (int k = 0; k < 8; k++)
                sum += tmp[k];

            for (; i < len; i++)
                sum += Unsafe.Add(ref r0, i);

            return sum;
        }

        public static long SumLong(ReadOnlySpan<long> values)
        {
            long sum = 0;
            for (int i = 0; i < values.Length; i++)
                sum += values[i];
            return sum;
        }
    }
}
