using System;

namespace SlidingRank.ML.Advanced
{
    internal sealed class SparseRandomProjector
    {
        private readonly int _inputDim;
        private readonly int _projDim;
        private readonly int _k;

        // for each input feature d:we have k outputs indices and signs
        private readonly int[] _idx; // length inputDim*k
        private readonly sbyte[] _sign; // length inputDim*k

        private readonly float _scale;

        public int InputDim => _inputDim;
        public int ProjDim => _projDim;

        public SparseRandomProjector(int inputDim, int projDim, int hashesPerFeature, int seed)
        {
            if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
            if (projDim <= 0) throw new ArgumentOutOfRangeException(nameof(projDim));
            if (hashesPerFeature <= 0) throw new ArgumentOutOfRangeException(nameof(hashesPerFeature));

            _inputDim = inputDim;
            _projDim = projDim;
            _k = hashesPerFeature;

            _idx = new int[inputDim * _k];
            _sign = new sbyte[inputDim * _k];

            var rng = new Random(seed);

            for (int d = 0; d < inputDim; d++)
            {
                for (int t = 0; t < _k; t++)
                {
                    int off = d * _k + t;
                    _idx[off] = rng.Next(_projDim);
                    _sign[off] = (sbyte)(rng.Next(2) == 0 ? -1 : 1);
                }
            }

            _scale = 1.0f / MathF.Sqrt(_k); // normalize variance
        }

        public void Project(ReadOnlySpan<float> x, Span<float> y)
        {
            if (x.Length != _inputDim) throw new ArgumentException("Input dim mismatch.");
            if (y.Length != _projDim) throw new ArgumentException("Proj dim mismatch.");

            y.Clear();

            for (int d = 0; d < _inputDim; d++)
            {
                float v = x[d];
                if (float.IsNaN(v)) v = 0;

                int baseOff = d * _k;

                for (int t = 0; t < _k; t++)
                {
                    int off = baseOff + t;
                    int j = _idx[off];
                    y[j] += v * _sign[off];
                }
            }

            if (_scale != 1)
            {
                for (int j = 0; j < _projDim; j++)
                    y[j] *= _scale;
            }
        }
    }
}
