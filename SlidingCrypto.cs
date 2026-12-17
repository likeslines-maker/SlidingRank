using System.Security.Cryptography;
using System.Text;

namespace SlidingRank.Crypto
{
    public class SlidingCrypto
    {
        private readonly Dictionary<byte, byte[]> _sBoxTable;
        private readonly Dictionary<byte, byte[]> _inverseSBoxTable;
        private readonly Dictionary<(byte, byte), byte> _galoisTable;

        public SlidingCrypto()
        {
            _sBoxTable = new Dictionary<byte, byte[]>();
            _inverseSBoxTable = new Dictionary<byte, byte[]>();
            _galoisTable = new Dictionary<(byte, byte), byte>();

            InitializeTables();
        }

        private void InitializeTables()
        {
            // Таблица S-Box для AES
            for (int i = 0; i < 256; i++)
            {
                byte b = (byte)i;
                byte s = CalculateAesSBox(b);
                _sBoxTable[b] = new byte[] { s };

                byte inv = CalculateAesInverseSBox(b);
                _inverseSBoxTable[b] = new byte[] { inv };
            }

            // Таблица умножения в поле Галуа
            Parallel.For(0, 256, a =>
            {
                for (int b = 0; b < 256; b++)
                {
                    _galoisTable[((byte)a, (byte)b)] = GfMultiply((byte)a, (byte)b);
                }
            });
        }

        private byte CalculateAesSBox(byte b)
        {
            // Упрощенная версия S-Box AES
            byte s = b;

            // Аффинное преобразование
            s = (byte)(s ^ ((s << 1) | (s >> 7)) ^ ((s << 2) | (s >> 6)) ^
                       ((s << 3) | (s >> 5)) ^ ((s << 4) | (s >> 4)) ^ 0x63);

            return s;
        }

        private byte CalculateAesInverseSBox(byte b)
        {
            // Обратное преобразование
            byte s = b;
            s = (byte)(((s << 1) | (s >> 7)) ^ ((s << 3) | (s >> 5)) ^
                       ((s << 6) | (s >> 2)) ^ 0x05);
            return s;
        }

        private byte GfMultiply(byte a, byte b)
        {
            byte p = 0;
            byte counter;
            byte hi_bit_set;

            for (counter = 0; counter < 8; counter++)
            {
                if ((b & 1) != 0)
                    p ^= a;

                hi_bit_set = (byte)(a & 0x80);
                a <<= 1;

                if (hi_bit_set != 0)
                    a ^= 0x1b; // Полином x^8 + x^4 + x^3 + x + 1

                b >>= 1;
            }

            return p;
        }

        public byte[] EncryptBlock(byte[] block, byte[] key)
        {
            // Упрощенный AES через таблицы
            var state = (byte[])block.Clone();

            // AddRoundKey
            for (int i = 0; i < 16; i++)
                state[i] ^= key[i];

            // 9 раундов
            for (int round = 0; round < 9; round++)
            {
                // SubBytes через таблицу
                for (int i = 0; i < 16; i++)
                    state[i] = _sBoxTable[state[i]][0];

                // ShiftRows
                ShiftRows(state);

                // MixColumns через таблицу Галуа
                MixColumns(state);

                // AddRoundKey
                for (int i = 0; i < 16; i++)
                    state[i] ^= key[(round * 4 + i) % key.Length];
            }

            // Final round
            for (int i = 0; i < 16; i++)
                state[i] = _sBoxTable[state[i]][0];

            ShiftRows(state);

            for (int i = 0; i < 16; i++)
                state[i] ^= key[^Math.Min(16, key.Length - i)];

            return state;
        }

        private void ShiftRows(byte[] state)
        {
            // Первая строка не сдвигается

            // Вторая строка: сдвиг на 1
            byte temp = state[1];
            state[1] = state[5];
            state[5] = state[9];
            state[9] = state[13];
            state[13] = temp;

            // Третья строка: сдвиг на 2
            (state[2], state[10]) = (state[10], state[2]);
            (state[6], state[14]) = (state[14], state[6]);

            // Четвертая строка: сдвиг на 3
            temp = state[3];
            state[3] = state[15];
            state[15] = state[11];
            state[11] = state[7];
            state[7] = temp;
        }

        private void MixColumns(byte[] state)
        {
            for (int i = 0; i < 4; i++)
            {
                int offset = i * 4;
                byte s0 = state[offset];
                byte s1 = state[offset + 1];
                byte s2 = state[offset + 2];
                byte s3 = state[offset + 3];

                state[offset] = (byte)(_galoisTable[(2, s0)] ^ _galoisTable[(3, s1)] ^ s2 ^ s3);
                state[offset + 1] = (byte)(s0 ^ _galoisTable[(2, s1)] ^ _galoisTable[(3, s2)] ^ s3);
                state[offset + 2] = (byte)(s0 ^ s1 ^ _galoisTable[(2, s2)] ^ _galoisTable[(3, s3)]);
                state[offset + 3] = (byte)(_galoisTable[(3, s0)] ^ s1 ^ s2 ^ _galoisTable[(2, s3)]);
            }
        }

        public byte[] Hash(byte[] data)
        {
            // Упрощенный хеш через таблицы
            uint hash = 2166136261;

            foreach (byte b in data)
            {
                hash ^= b;
                hash *= 16777619;

                // Используем таблицу для дополнительного перемешивания
                hash ^= _sBoxTable[(byte)hash][0];
            }

            return BitConverter.GetBytes(hash);
        }

        public byte[] Compress(byte[] data)
        {
            // Простое сжатие через таблицу замен
            var compressed = new List<byte>();
            var dictionary = new Dictionary<string, byte>();
            byte nextCode = 0;

            for (int i = 0; i < data.Length; i += 2)
            {
                if (i + 1 < data.Length)
                {
                    string pair = $"{data[i]:X2}{data[i + 1]:X2}";

                    if (!dictionary.ContainsKey(pair))
                    {
                        dictionary[pair] = nextCode++;
                        compressed.Add(data[i]);
                        compressed.Add(data[i + 1]);
                    }
                    else
                    {
                        compressed.Add(0xFF); // Маркер сжатия
                        compressed.Add(dictionary[pair]);
                    }
                }
                else
                {
                    compressed.Add(data[i]);
                }
            }

            return compressed.ToArray();
        }
    }
}