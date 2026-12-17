using System;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;

namespace SlidingRank.FastCalc
{
    internal static class FastCalcNIlCompiler
    {
        // Delegates we generate:
        // - array vars:(this,vars[]) -> double
        // - flat vars:(this,flat[],baseIndex) -> double
        internal static Func<FastCalcN, double[], double> CompileArrayEvaluator(InstrN[] code, bool useTables)
        {
            if (code == null) throw new ArgumentNullException(nameof(code));

            var dm = new DynamicMethod(
 "FastCalcN_Eval_Array",
 typeof(double),
 new[] { typeof(FastCalcN), typeof(double[]) },
 owner: typeof(FastCalcN),
 skipVisibility: true);


            var il = dm.GetILGenerator();

            int maxStack = ComputeMaxStack(code);
            var stackLocals = DeclareStackLocals(il, maxStack);

            // locals for temp doubles in Clamp comparisons
            LocalBuilder tmpX = il.DeclareLocal(typeof(double));
            LocalBuilder tmpLo = il.DeclareLocal(typeof(double));
            LocalBuilder tmpHi = il.DeclareLocal(typeof(double));

            int sp = 0;

            // helper:load tables field (FastCalcN._tables)
            FieldInfo fiTables = typeof(FastCalcN).GetField("_tables", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException("FastCalcN._tables not found (private field expected).");

            MethodInfo miMathAbs = typeof(Math).GetMethod(nameof(Math.Abs), new[] { typeof(double) })!;
            MethodInfo miMathMin = typeof(Math).GetMethod(nameof(Math.Min), new[] { typeof(double), typeof(double) })!;
            MethodInfo miMathMax = typeof(Math).GetMethod(nameof(Math.Max), new[] { typeof(double), typeof(double) })!;
            MethodInfo miMathSin = typeof(Math).GetMethod(nameof(Math.Sin), new[] { typeof(double) })!;
            MethodInfo miMathCos = typeof(Math).GetMethod(nameof(Math.Cos), new[] { typeof(double) })!;
            MethodInfo miMathExp = typeof(Math).GetMethod(nameof(Math.Exp), new[] { typeof(double) })!;
            MethodInfo miMathLog = typeof(Math).GetMethod(nameof(Math.Log), new[] { typeof(double) })!;

            MethodInfo miTabSin = typeof(FastMathTables).GetMethod("Sin", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabCos = typeof(FastMathTables).GetMethod("Cos", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabExp = typeof(FastMathTables).GetMethod("Exp", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabLog = typeof(FastMathTables).GetMethod("Log", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;

            for (int ip = 0; ip < code.Length; ip++)
            {
                var ins = code[ip];

                switch (ins.Op)
                {
                    case OpCodeN.PushVar:
                        {
                            // stack[sp++] = vars[ins.I]
                            il.Emit(OpCodes.Ldarg_1); // vars[]
                            EmitLdcI4(il, ins.I);
                            il.Emit(OpCodes.Ldelem_R8); // vars[i]
                            il.Emit(OpCodes.Stloc, stackLocals[sp++]);
                            break;
                        }
                    case OpCodeN.PushConst:
                        {
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Stloc, stackLocals[sp++]);
                            break;
                        }

                    case OpCodeN.Add:
                        {
                            // a+b
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Add);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Sub:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Sub);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Mul:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }

                    case OpCodeN.AddConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Add);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.SubConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Sub);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.MulConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.DivConstInv:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D); // inv
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }

                    case OpCodeN.Neg:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Neg);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.Abs:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathAbs);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }

                    case OpCodeN.Sin:
                    case OpCodeN.Cos:
                    case OpCodeN.Exp:
                    case OpCodeN.Log:
                        {
                            // if useTables:true call this._tables.Method(x)
                            // else call Math.Method(x)
                            if (useTables)
                            {
                                il.Emit(OpCodes.Ldarg_0); // this
                                il.Emit(OpCodes.Ldfld, fiTables); // _tables (FastMathTables)
                                il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]); // x

                                MethodInfo mi = ins.Op switch
                                {
                                    OpCodeN.Sin => miTabSin,
                                    OpCodeN.Cos => miTabCos,
                                    OpCodeN.Exp => miTabExp,
                                    _ => miTabLog
                                };

                                il.Emit(OpCodes.Callvirt, mi);
                                il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            }
                            else
                            {
                                il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);

                                MethodInfo mi = ins.Op switch
                                {
                                    OpCodeN.Sin => miMathSin,
                                    OpCodeN.Cos => miMathCos,
                                    OpCodeN.Exp => miMathExp,
                                    _ => miMathLog
                                };

                                il.Emit(OpCodes.Call, mi);
                                il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            }
                            break;
                        }

                    case OpCodeN.Min:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathMin);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Max:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathMax);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Clamp:
                        {
                            // stack:...,x,lo,hi
                            // x = clamp(x,lo,hi)
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 3]);
                            il.Emit(OpCodes.Stloc, tmpX);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Stloc, tmpLo);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Stloc, tmpHi);

                            Label lblCheckHi = il.DefineLabel();
                            Label lblDone = il.DefineLabel();

                            // if (x < lo) x = lo;
                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Ldloc, tmpLo);
                            il.Emit(OpCodes.Bge_Un, lblCheckHi);
                            il.Emit(OpCodes.Ldloc, tmpLo);
                            il.Emit(OpCodes.Stloc, tmpX);
                            il.Emit(OpCodes.Br_S, lblDone);

                            // else if (x > hi) x = hi;
                            il.MarkLabel(lblCheckHi);
                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Ldloc, tmpHi);
                            il.Emit(OpCodes.Ble_Un, lblDone);
                            il.Emit(OpCodes.Ldloc, tmpHi);
                            il.Emit(OpCodes.Stloc, tmpX);

                            il.MarkLabel(lblDone);

                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 3]);

                            sp -= 2; // pop lo,hi
                            break;
                        }

                    default:
                        throw new NotSupportedException($"IL compiler:unsupported opcode {ins.Op}");
                }
            }

            if (sp <= 0) il.Emit(OpCodes.Ldc_R8, 0.0);
            else il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);

            il.Emit(OpCodes.Ret);

            return (Func<FastCalcN, double[], double>)dm.CreateDelegate(typeof(Func<FastCalcN, double[], double>));
        }

        internal static Func<FastCalcN, double[], int, double> CompileFlatEvaluator(InstrN[] code, bool useTables, int varCount)
        {
            if (code == null) throw new ArgumentNullException(nameof(code));
            if (varCount <= 0) throw new ArgumentOutOfRangeException(nameof(varCount));

            var dm = new DynamicMethod(
 "FastCalcN_Eval_Flat",
 typeof(double),
 new[] { typeof(FastCalcN), typeof(double[]), typeof(int) },
 owner: typeof(FastCalcN),
 skipVisibility: true);

            var il = dm.GetILGenerator();

            int maxStack = ComputeMaxStack(code);
            var stackLocals = DeclareStackLocals(il, maxStack);

            LocalBuilder tmpX = il.DeclareLocal(typeof(double));
            LocalBuilder tmpLo = il.DeclareLocal(typeof(double));
            LocalBuilder tmpHi = il.DeclareLocal(typeof(double));

            FieldInfo fiTables = typeof(FastCalcN).GetField("_tables", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException("FastCalcN._tables not found (private field expected).");

            MethodInfo miMathAbs = typeof(Math).GetMethod(nameof(Math.Abs), new[] { typeof(double) })!;
            MethodInfo miMathMin = typeof(Math).GetMethod(nameof(Math.Min), new[] { typeof(double), typeof(double) })!;
            MethodInfo miMathMax = typeof(Math).GetMethod(nameof(Math.Max), new[] { typeof(double), typeof(double) })!;
            MethodInfo miMathSin = typeof(Math).GetMethod(nameof(Math.Sin), new[] { typeof(double) })!;
            MethodInfo miMathCos = typeof(Math).GetMethod(nameof(Math.Cos), new[] { typeof(double) })!;
            MethodInfo miMathExp = typeof(Math).GetMethod(nameof(Math.Exp), new[] { typeof(double) })!;
            MethodInfo miMathLog = typeof(Math).GetMethod(nameof(Math.Log), new[] { typeof(double) })!;

            MethodInfo miTabSin = typeof(FastMathTables).GetMethod("Sin", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabCos = typeof(FastMathTables).GetMethod("Cos", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabExp = typeof(FastMathTables).GetMethod("Exp", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;
            MethodInfo miTabLog = typeof(FastMathTables).GetMethod("Log", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, new[] { typeof(double) }, null)!;

            int sp = 0;

            for (int ip = 0; ip < code.Length; ip++)
            {
                var ins = code[ip];

                switch (ins.Op)
                {
                    case OpCodeN.PushVar:
                        {
                            // flat[baseIndex + idx]
                            il.Emit(OpCodes.Ldarg_1); // flat[]
                            il.Emit(OpCodes.Ldarg_2); // baseIndex
                            EmitLdcI4(il, ins.I);
                            il.Emit(OpCodes.Add);
                            il.Emit(OpCodes.Ldelem_R8);
                            il.Emit(OpCodes.Stloc, stackLocals[sp++]);
                            break;
                        }
                    case OpCodeN.PushConst:
                        {
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Stloc, stackLocals[sp++]);
                            break;
                        }

                    // same ops as array evaluator
                    case OpCodeN.Add:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Add);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Sub:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Sub);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Mul:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }

                    case OpCodeN.AddConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Add);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.SubConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Sub);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.MulConst:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.DivConstInv:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Ldc_R8, ins.D);
                            il.Emit(OpCodes.Mul);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }

                    case OpCodeN.Neg:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Neg);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }
                    case OpCodeN.Abs:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathAbs);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            break;
                        }

                    case OpCodeN.Sin:
                    case OpCodeN.Cos:
                    case OpCodeN.Exp:
                    case OpCodeN.Log:
                        {
                            if (useTables)
                            {
                                il.Emit(OpCodes.Ldarg_0);
                                il.Emit(OpCodes.Ldfld, fiTables);
                                il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);

                                MethodInfo mi = ins.Op switch
                                {
                                    OpCodeN.Sin => miTabSin,
                                    OpCodeN.Cos => miTabCos,
                                    OpCodeN.Exp => miTabExp,
                                    _ => miTabLog
                                };

                                il.Emit(OpCodes.Callvirt, mi);
                                il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            }
                            else
                            {
                                il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);

                                MethodInfo mi = ins.Op switch
                                {
                                    OpCodeN.Sin => miMathSin,
                                    OpCodeN.Cos => miMathCos,
                                    OpCodeN.Exp => miMathExp,
                                    _ => miMathLog
                                };

                                il.Emit(OpCodes.Call, mi);
                                il.Emit(OpCodes.Stloc, stackLocals[sp - 1]);
                            }
                            break;
                        }

                    case OpCodeN.Min:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathMin);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Max:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);
                            il.Emit(OpCodes.Call, miMathMax);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 2]);
                            sp -= 1;
                            break;
                        }
                    case OpCodeN.Clamp:
                        {
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 3]); il.Emit(OpCodes.Stloc, tmpX);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 2]); il.Emit(OpCodes.Stloc, tmpLo);
                            il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]); il.Emit(OpCodes.Stloc, tmpHi);

                            Label lblCheckHi = il.DefineLabel();
                            Label lblDone = il.DefineLabel();

                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Ldloc, tmpLo);
                            il.Emit(OpCodes.Bge_Un, lblCheckHi);
                            il.Emit(OpCodes.Ldloc, tmpLo);
                            il.Emit(OpCodes.Stloc, tmpX);
                            il.Emit(OpCodes.Br_S, lblDone);

                            il.MarkLabel(lblCheckHi);
                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Ldloc, tmpHi);
                            il.Emit(OpCodes.Ble_Un, lblDone);
                            il.Emit(OpCodes.Ldloc, tmpHi);
                            il.Emit(OpCodes.Stloc, tmpX);

                            il.MarkLabel(lblDone);
                            il.Emit(OpCodes.Ldloc, tmpX);
                            il.Emit(OpCodes.Stloc, stackLocals[sp - 3]);

                            sp -= 2;
                            break;
                        }

                    default:
                        throw new NotSupportedException($"IL compiler:unsupported opcode {ins.Op}");
                }
            }

            if (sp <= 0) il.Emit(OpCodes.Ldc_R8, 0.0);
            else il.Emit(OpCodes.Ldloc, stackLocals[sp - 1]);

            il.Emit(OpCodes.Ret);

            return (Func<FastCalcN, double[], int, double>)dm.CreateDelegate(typeof(Func<FastCalcN, double[], int, double>));
        }

        private static int ComputeMaxStack(InstrN[] code)
        {
            int sp = 0;
            int max = 0;
            for (int i = 0; i < code.Length; i++)
            {
                switch (code[i].Op)
                {
                    case OpCodeN.PushVar:
                    case OpCodeN.PushConst:
                        sp++; break;

                    case OpCodeN.Add:
                    case OpCodeN.Sub:
                    case OpCodeN.Mul:
                    case OpCodeN.Min:
                    case OpCodeN.Max:
                        sp--; break; // pop2 push1

                    case OpCodeN.Clamp:
                        sp -= 2; break; // pop3 push1 => -2

                    // unary/const ops keep sp
                    default:
                        break;
                }
                if (sp > max) max = sp;
                if (sp < 0) throw new InvalidOperationException("Bad bytecode stack underflow.");
            }
            return Math.Max(1, max);
        }

        private static LocalBuilder[] DeclareStackLocals(ILGenerator il, int count)
        {
            var locals = new LocalBuilder[count];
            for (int i = 0; i < count; i++)
                locals[i] = il.DeclareLocal(typeof(double));
            return locals;
        }

        private static void EmitLdcI4(ILGenerator il, int value)
        {
            // micro-opt for small ints
            switch (value)
            {
                case -1: il.Emit(OpCodes.Ldc_I4_M1); break;
                case 0: il.Emit(OpCodes.Ldc_I4_0); break;
                case 1: il.Emit(OpCodes.Ldc_I4_1); break;
                case 2: il.Emit(OpCodes.Ldc_I4_2); break;
                case 3: il.Emit(OpCodes.Ldc_I4_3); break;
                case 4: il.Emit(OpCodes.Ldc_I4_4); break;
                case 5: il.Emit(OpCodes.Ldc_I4_5); break;
                case 6: il.Emit(OpCodes.Ldc_I4_6); break;
                case 7: il.Emit(OpCodes.Ldc_I4_7); break;
                case 8: il.Emit(OpCodes.Ldc_I4_8); break;
                default:
                    if (value >= sbyte.MinValue && value <= sbyte.MaxValue)
                        il.Emit(OpCodes.Ldc_I4_S, (sbyte)value);
                    else
                        il.Emit(OpCodes.Ldc_I4, value);
                    break;
            }
        }
    }
}
