namespace SlidingRank.Core
{
    public class OptimizedSlidingEngine
    {
        private readonly int _blockSize;
        private readonly int[] _blockTable;
        private readonly int _base;
        private readonly int _divisor; // ПАТЧ 4: предвычисленный делитель

        public OptimizedSlidingEngine(int blockSize = 4, int @base = 10)
        {
            _blockSize = blockSize;
            _base = @base;

            // ПАТЧ 4: предвычисляем делитель вместо Math.Pow
            _divisor = 1;
            for (int i = 0; i < blockSize; i++)
                _divisor *= @base;

            // ПАТЧ 4: используем предвычисленный размер
            _blockTable = new int[_divisor];

            PrecomputeBlockTable();
        }

        private void PrecomputeBlockTable()
        {
            for (int i = 0; i < _blockTable.Length; i++)
            {
                int sum = 0;
                int n = i;

                for (int j = 0; j < _blockSize; j++)
                {
                    sum += (n % _base) * (n % _base);
                    n /= _base;
                }

                _blockTable[i] = sum;
            }
        }

        public int Evaluate(int number, Func<int, int> transform)
        {
            int result = 0;
            int n = Math.Abs(number);

            // ПАТЧ 4: используем предвычисленный _divisor
            while (n > 0)
            {
                int block = n % _divisor;
                result += transform(_blockTable[block]);
                n /= _divisor;
            }

            return result;
        }

        // Специализированные методы для частых операций
        public int SumOfSquares(int number)
        {
            int result = 0;
            int n = Math.Abs(number);

            // ПАТЧ 4: используем предвычисленный _divisor
            while (n > 0)
            {
                result += _blockTable[n % _divisor];
                n /= _divisor;
            }

            return result;
        }

        public int SumOfDigits(int number)
        {
            int result = 0;
            int n = Math.Abs(number);

            while (n > 0)
            {
                result += n % _base;
                n /= _base;
            }

            return result;
        }
    }
}