namespace SlidingRank.FastOps
{
    public class FastMultiplier
    {
        private readonly int _base;
        private readonly long[,] _multiplicationTable;
        private readonly long[,] _additionTable;
        private readonly long[,] _subtractionTable;

        public FastMultiplier(int @base = 100)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));

            _base = @base;
            _multiplicationTable = new long[_base, _base];
            _additionTable = new long[_base, _base];
            _subtractionTable = new long[_base, _base];

            InitializeTables();
        }

        private void InitializeTables()
        {
            Parallel.For(0, _base, a =>
            {
                for (int b = 0; b < _base; b++)
                {
                    _multiplicationTable[a, b] = (long)a * b;
                    _additionTable[a, b] = (long)a + b;
                    _subtractionTable[a, b] = (long)a - b;
                }
            });
        }

        public long Multiply(long x, long y)
        {
            if (x == 0 || y == 0) return 0;
            if (x == 1) return y;
            if (y == 1) return x;

            bool negative = (x < 0) ^ (y < 0);
            x = Math.Abs(x);
            y = Math.Abs(y);

            // Для маленьких чисел используем прямую таблицу
            if (x < _base && y < _base)
                return negative ? -_multiplicationTable[(int)x, (int)y] : _multiplicationTable[(int)x, (int)y];

            // Для больших чисел разбиваем на блоки
            var xBlocks = SplitIntoBlocks(x);
            var yBlocks = SplitIntoBlocks(y);

            long result = 0;

            for (int i = 0; i < xBlocks.Count; i++)
            {
                for (int j = 0; j < yBlocks.Count; j++)
                {
                    long blockProduct = _multiplicationTable[xBlocks[i], yBlocks[j]];
                    long position = (long)Math.Pow(_base, i + j);
                    result += blockProduct * position;
                }
            }

            return negative ? -result : result;
        }

        private List<int> SplitIntoBlocks(long number)
        {
            var blocks = new List<int>();

            if (number == 0)
            {
                blocks.Add(0);
                return blocks;
            }

            long n = number;

            while (n > 0)
            {
                blocks.Add((int)(n % _base));
                n /= _base;
            }

            return blocks;
        }

        public long Add(long x, long y)
        {
            if (x >= 0 && x < _base && y >= 0 && y < _base)
                return _additionTable[(int)x, (int)y];

            return x + y;
        }

        public long Subtract(long x, long y)
        {
            if (x >= 0 && x < _base && y >= 0 && y < _base)
                return _subtractionTable[(int)x, (int)y];

            return x - y;
        }

        public long Power(long x, int exponent)
        {
            if (exponent == 0) return 1;
            if (exponent == 1) return x;
            if (x == 0) return 0;
            if (x == 1) return 1;

            long result = 1;
            long baseValue = x;
            int exp = exponent;

            while (exp > 0)
            {
                if ((exp & 1) == 1)
                    result = Multiply(result, baseValue);

                baseValue = Multiply(baseValue, baseValue);
                exp >>= 1;
            }

            return result;
        }

        public void Warmup()
        {
            Parallel.For(0, 1000, i =>
            {
                Multiply(i, i);
                Add(i, i);
                Subtract(i, 0);
            });
        }

        public long[,] GetMultiplicationTable() => _multiplicationTable;
        public long[,] GetAdditionTable() => _additionTable;
        public long[,] GetSubtractionTable() => _subtractionTable;
        public int Base => _base;
    }
}