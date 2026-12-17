using SlidingRank.Core;
using System.Text.Json;

namespace SlidingRank.Persistence
{
    public class TableStorage
    {
        public static void SaveToFile<TKey, TValue>(
            RankTable<TKey, TValue> table,
            string filePath) where TKey : notnull
        {
            var data = new TableData<TKey, TValue>
            {
                Base = table.Base,
                Entries = table.GetCacheSnapshot()
            };

            var json = JsonSerializer.Serialize(data, new JsonSerializerOptions
            {
                WriteIndented = true,
                IncludeFields = true
            });

            File.WriteAllText(filePath, json);
        }

        public static RankTable<TKey, TValue> LoadFromFile<TKey, TValue>(
            string filePath,
            Func<int, TValue> generator) where TKey : notnull
        {
            var json = File.ReadAllText(filePath);
            var data = JsonSerializer.Deserialize<TableData<TKey, TValue>>(json);

            if (data == null)
                throw new InvalidOperationException("Failed to load table data");

            var table = new RankTable<TKey, TValue>(data.Base, generator);

            foreach (var entry in data.Entries)
            {
                table.Set(entry.Key, entry.Value);
            }

            return table;
        }

        public static void SaveBinary<T>(T[] table, string filePath)
        {
            using var stream = File.Create(filePath);
            using var writer = new BinaryWriter(stream);

            writer.Write(table.Length);

            // Определяем размер элемента в байтах
            int elementSize = GetElementSize<T>();

            // Сохраняем тип данных
            writer.Write(typeof(T).FullName ?? typeof(T).Name);

            foreach (var item in table)
            {
                if (item is int intValue)
                    writer.Write(intValue);
                else if (item is float floatValue)
                    writer.Write(floatValue);
                else if (item is double doubleValue)
                    writer.Write(doubleValue);
                else if (item is byte byteValue)
                    writer.Write(byteValue);
                else if (item is long longValue)
                    writer.Write(longValue);
                else if (item is string stringValue)
                    writer.Write(stringValue);
                else if (item is short shortValue)
                    writer.Write(shortValue);
                else if (item is ushort ushortValue)
                    writer.Write(ushortValue);
                else if (item is uint uintValue)
                    writer.Write(uintValue);
                else if (item is ulong ulongValue)
                    writer.Write(ulongValue);
                else if (item is bool boolValue)
                    writer.Write(boolValue);
                else
                    throw new NotSupportedException($"Type {typeof(T)} not supported for binary serialization");
            }
        }

        public static T[] LoadBinary<T>(string filePath)
        {
            using var stream = File.OpenRead(filePath);
            using var reader = new BinaryReader(stream);

            int length = reader.ReadInt32();
            string typeName = reader.ReadString();

            // Проверяем тип (опционально)
            if (typeName != typeof(T).FullName && typeName != typeof(T).Name)
            {
                Console.WriteLine($"Warning: Type mismatch. Expected {typeof(T).Name}, got {typeName}");
            }

            var table = new T[length];

            for (int i = 0; i < length; i++)
            {
                table[i] = ReadValue<T>(reader);
            }

            return table;
        }

        private static T ReadValue<T>(BinaryReader reader)
        {
            if (typeof(T) == typeof(int))
                return (T)(object)reader.ReadInt32();
            else if (typeof(T) == typeof(float))
                return (T)(object)reader.ReadSingle();
            else if (typeof(T) == typeof(double))
                return (T)(object)reader.ReadDouble();
            else if (typeof(T) == typeof(byte))
                return (T)(object)reader.ReadByte();
            else if (typeof(T) == typeof(long))
                return (T)(object)reader.ReadInt64();
            else if (typeof(T) == typeof(string))
                return (T)(object)reader.ReadString();
            else if (typeof(T) == typeof(short))
                return (T)(object)reader.ReadInt16();
            else if (typeof(T) == typeof(ushort))
                return (T)(object)reader.ReadUInt16();
            else if (typeof(T) == typeof(uint))
                return (T)(object)reader.ReadUInt32();
            else if (typeof(T) == typeof(ulong))
                return (T)(object)reader.ReadUInt64();
            else if (typeof(T) == typeof(bool))
                return (T)(object)reader.ReadBoolean();
            else
                throw new NotSupportedException($"Type {typeof(T)} not supported for binary deserialization");
        }

        private static int GetElementSize<T>()
        {
            return Type.GetTypeCode(typeof(T)) switch
            {
                TypeCode.Int32 => 4,
                TypeCode.Single => 4,
                TypeCode.Double => 8,
                TypeCode.Byte => 1,
                TypeCode.Int64 => 8,
                TypeCode.Int16 => 2,
                TypeCode.UInt16 => 2,
                TypeCode.UInt32 => 4,
                TypeCode.UInt64 => 8,
                TypeCode.Boolean => 1,
                TypeCode.String => -1, // Переменная длина
                _ => throw new NotSupportedException($"Type {typeof(T)} not supported")
            };
        }

        // Упрощенная версия FileMappedTable без generic constraints
        public class FileMappedTable : IDisposable
        {
            private readonly FileStream _fileStream;
            private readonly BinaryReader _reader;
            private readonly BinaryWriter _writer;
            private readonly long _elementCount;
            private readonly int _elementSize;
            private bool _disposed;

            public FileMappedTable(string filePath, long elementCount, int elementSize)
            {
                _elementCount = elementCount;
                _elementSize = elementSize;

                _fileStream = new FileStream(
                    filePath,
                    FileMode.OpenOrCreate,
                    FileAccess.ReadWrite,
                    FileShare.Read);

                // Увеличиваем файл если нужно
                long requiredSize = elementCount * elementSize;
                if (_fileStream.Length < requiredSize)
                {
                    _fileStream.SetLength(requiredSize);
                }

                _reader = new BinaryReader(_fileStream);
                _writer = new BinaryWriter(_fileStream);
            }

            public T Read<T>(long index) where T : unmanaged
            {
                if (index < 0 || index >= _elementCount)
                    throw new IndexOutOfRangeException();

                _fileStream.Seek(index * _elementSize, SeekOrigin.Begin);

                return typeof(T).Name switch
                {
                    "Int32" => (T)(object)_reader.ReadInt32(),
                    "Single" => (T)(object)_reader.ReadSingle(),
                    "Double" => (T)(object)_reader.ReadDouble(),
                    "Byte" => (T)(object)_reader.ReadByte(),
                    "Int64" => (T)(object)_reader.ReadInt64(),
                    _ => throw new NotSupportedException($"Type {typeof(T)} not supported")
                };
            }

            public void Write<T>(long index, T value) where T : unmanaged
            {
                if (index < 0 || index >= _elementCount)
                    throw new IndexOutOfRangeException();

                _fileStream.Seek(index * _elementSize, SeekOrigin.Begin);

                switch (value)
                {
                    case int intValue:
                        _writer.Write(intValue);
                        break;
                    case float floatValue:
                        _writer.Write(floatValue);
                        break;
                    case double doubleValue:
                        _writer.Write(doubleValue);
                        break;
                    case byte byteValue:
                        _writer.Write(byteValue);
                        break;
                    case long longValue:
                        _writer.Write(longValue);
                        break;
                    default:
                        throw new NotSupportedException($"Type {typeof(T)} not supported");
                }
            }

            public void Dispose()
            {
                if (!_disposed)
                {
                    _reader?.Dispose();
                    _writer?.Dispose();
                    _fileStream?.Dispose();
                    _disposed = true;
                }
            }
        }

        [Serializable]
        private class TableData<TKey, TValue> where TKey : notnull
        {
            public int Base { get; set; }
            public Dictionary<TKey, TValue> Entries { get; set; } = new();
        }
    }
}