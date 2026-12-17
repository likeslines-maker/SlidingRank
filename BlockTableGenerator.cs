namespace SlidingRank.FastOps
{
    public static class BlockTableGenerator
    {
        public static int[] GenerateSumOfSquaresTable(int @base, int blockSize)
        {
            if (@base <= 1)
                throw new ArgumentException("Base must be > 1");
            if (blockSize <= 0)
                throw new ArgumentException("BlockSize must be > 0");

            // Быстрое вычисление размера таблицы
            int tableSize = 1;
            for (int i = 0; i < blockSize; i++)
                tableSize *= @base;

            var table = new int[tableSize];
            var digitSquares = new int[@base];

            // Предвычисляем квадраты цифр
            for (int i = 0; i < @base; i++)
                digitSquares[i] = i * i;

            // Заполняем таблицу
            for (int i = 0; i < tableSize; i++)
            {
                int n = i;
                int sum = 0;

                for (int j = 0; j < blockSize; j++)
                {
                    sum += digitSquares[n % @base];
                    n /= @base;
                }

                table[i] = sum;
            }

            return table;
        }

        public static int PowInt(int @base, int exp)
        {
            int result = 1;
            for (int i = 0; i < exp; i++)
                result *= @base;
            return result;
        }
    }
}