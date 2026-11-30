#pragma once

#include <cuda_runtime.h>

// 1 x unsigned
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned;
using u64 = unsigned long long;

// 2 x unsigned
using u8x2 = uchar2;
using u16x2 = ushort2;
using u32x2 = uint2;
using u64x2 = ulonglong2;

// 4 x unsigned
using u8x4 = uchar4;
using u16x4 = ushort4;
using u32x4 = uint4;
using u64x4 = ulonglong4_32a;

// 1 x float
using f16 = __half;
using f32 = float;
using f64 = double;
using f128 = __float128;

// 2 x float
using f32x2 = float2;
using f64x2 = double2;

// 4 x float
using f32x4 = float4;
using f64x4 = double4_32a;

// 1 x signed
using i8 = char;
using i16 = short;
using i32 = int;
using i64 = int long long;

// 2 x signed
using i8x2 = char2;
using i16x2 = short2;
using i32x2 = int2;
using i64x2 = longlong2;

// 4 x signed
using i8x4 = char4;
using i16x4 = short4;
using i32x4 = int4;
using i64x4 = longlong4_32a;
