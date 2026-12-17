using System;
using System.Threading;

namespace SlidingRank.FastCalc
{
    /// <summary>
    /// Простой open-addressing cache:key(ulong)->value(double).
    /// До ~2GB зависит от gcAllowVeryLargeObjects.
    /// </summary>
    internal sealed class QuantizedCache
    {
        private readonly ulong[] _keys;
        private readonly double[] _values;
        private readonly byte[] _states; // 0 empty,1 full

        private readonly int _mask;

        // striped locks (optional)
        private readonly object[]? _locks;

        public int Capacity => _keys.Length;

        public QuantizedCache(int capacityPowerOfTwo, bool threadSafe)
        {
            if (capacityPowerOfTwo < 1024) throw new ArgumentOutOfRangeException(nameof(capacityPowerOfTwo));
            if ((capacityPowerOfTwo & (capacityPowerOfTwo - 1)) != 0)
                throw new ArgumentException("capacity must be power of two.");

            _keys = new ulong[capacityPowerOfTwo];
            _values = new double[capacityPowerOfTwo];
            _states = new byte[capacityPowerOfTwo];
            _mask = capacityPowerOfTwo - 1;

            if (threadSafe)
            {
                _locks = new object[256];
                for (int i = 0; i < _locks.Length; i++) _locks[i] = new object();
            }
        }

        private static ulong Mix(ulong x)
        {
            // SplitMix64
            x += 0x9E3779B97F4A7C15UL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
            return x ^ (x >> 31);
        }

        public bool TryGet(ulong key, out double value)
        {
            int idx = (int)Mix(key) & _mask;

            for (int probe = 0; probe < 64; probe++)
            {
                if (_states[idx] == 0) break;
                if (_keys[idx] == key)
                {
                    value = _values[idx];
                    return true;
                }
                idx = (idx + 1) & _mask;
            }

            value = 0;
            return false;
        }

        public void Set(ulong key, double value)
        {
            int idx = (int)Mix(key) & _mask;

            if (_locks == null)
            {
                for (int probe = 0; probe < 256; probe++)
                {
                    if (_states[idx] == 0 || _keys[idx] == key)
                    {
                        _keys[idx] = key;
                        _values[idx] = value;
                        _states[idx] = 1;
                        return;
                    }
                    idx = (idx + 1) & _mask;
                }
                return; // table saturated; drop
            }

            // striped lock
            object gate = _locks[(idx) & (_locks.Length - 1)];
            lock (gate)
            {
                for (int probe = 0; probe < 256; probe++)
                {
                    if (_states[idx] == 0 || _keys[idx] == key)
                    {
                        _keys[idx] = key;
                        _values[idx] = value;
                        Volatile.Write(ref _states[idx], (byte)1);
                        return;
                    }
                    idx = (idx + 1) & _mask;
                }
            }
        }
    }
}
