using System.Numerics;

namespace SlidingRank.FastOps
{
    public static class SimdOps
    {
        public static float Sum(float[] data)
        {
            if (data == null || data.Length == 0)
                return 0;

            int i = 0;
            Vector<float> sumVector = Vector<float>.Zero;
            int vectorSize = Vector<float>.Count;

            // Обрабатываем векторными операциями
            for (; i <= data.Length - vectorSize; i += vectorSize)
            {
                var vector = new Vector<float>(data, i);
                sumVector += vector;
            }

            // Суммируем элементы вектора
            float sum = 0;
            for (int j = 0; j < vectorSize; j++)
            {
                sum += sumVector[j];
            }

            // Обрабатываем остаток
            for (; i < data.Length; i++)
            {
                sum += data[i];
            }

            return sum;
        }

        public static float Dot(float[] a, float[] b)
        {
            if (a == null || b == null || a.Length != b.Length)
                throw new ArgumentException("Arrays must be non-null and have same length");

            if (a.Length == 0)
                return 0;

            int i = 0;
            Vector<float> sumVector = Vector<float>.Zero;
            int vectorSize = Vector<float>.Count;

            // Обрабатываем векторными операциями
            for (; i <= a.Length - vectorSize; i += vectorSize)
            {
                var vectorA = new Vector<float>(a, i);
                var vectorB = new Vector<float>(b, i);
                sumVector += vectorA * vectorB;
            }

            // Суммируем элементы вектора
            float sum = 0;
            for (int j = 0; j < vectorSize; j++)
            {
                sum += sumVector[j];
            }

            // Обрабатываем остаток
            for (; i < a.Length; i++)
            {
                sum += a[i] * b[i];
            }

            return sum;
        }

        public static void Add(float[] a, float[] b, float[] result)
        {
            if (a == null || b == null || result == null ||
                a.Length != b.Length || a.Length != result.Length)
                throw new ArgumentException("Arrays must be non-null and have same length");

            int i = 0;
            int vectorSize = Vector<float>.Count;

            // Обрабатываем векторными операциями
            for (; i <= a.Length - vectorSize; i += vectorSize)
            {
                var vectorA = new Vector<float>(a, i);
                var vectorB = new Vector<float>(b, i);
                var vectorResult = vectorA + vectorB;
                vectorResult.CopyTo(result, i);
            }

            // Обрабатываем остаток
            for (; i < a.Length; i++)
            {
                result[i] = a[i] + b[i];
            }
        }
    }
}