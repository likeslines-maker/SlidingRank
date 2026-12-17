namespace SlidingRank.FastOps
{
    public static class FastConvolution
    {
        public static double[] Convolve(double[] a, double[] b)
        {
            int resultLength = a.Length + b.Length - 1;
            double[] result = new double[resultLength];

            for (int i = 0; i < a.Length; i++)
            {
                for (int j = 0; j < b.Length; j++)
                {
                    result[i + j] += a[i] * b[j];
                }
            }

            return result;
        }

        public static float[] Convolve(float[] a, float[] b)
        {
            int resultLength = a.Length + b.Length - 1;
            float[] result = new float[resultLength];

            for (int i = 0; i < a.Length; i++)
            {
                for (int j = 0; j < b.Length; j++)
                {
                    result[i + j] += a[i] * b[j];
                }
            }

            return result;
        }

        public static int[] Convolve(int[] a, int[] b)
        {
            int resultLength = a.Length + b.Length - 1;
            int[] result = new int[resultLength];

            for (int i = 0; i < a.Length; i++)
            {
                for (int j = 0; j < b.Length; j++)
                {
                    result[i + j] += a[i] * b[j];
                }
            }

            return result;
        }
    }
}