// poly_avx.hpp — 高性能多项式全家桶 (C++98, SIMD, FMA3, NTT 多模数)
//
// 本文件提供实系数/复系数/整数系数多项式的全面运算。
// PolyI 使用三个 NTT 模数的 CRT 精确合并（模数乘积 ≈ 4.7e26）。
//
// 作者: yuzheng2026 (与 DeepSeek AI 协作开发)
// 许可证: GNU GPLv3 or any later version
// 仓库: https://github.com/yuzheng2026/PolyAVX

#pragma once
#ifndef POLY_AVX_HPP
#define POLY_AVX_HPP

#include <vector>
#include <complex>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <utility>
#include <iostream>
#include <string>

#include <emmintrin.h>
#include <pmmintrin.h>
#ifdef __AVX__
#include <immintrin.h>
#endif

// ==================== NTT 模数配置（改这里即可换模数） ====================
// 要求：
//   1. 每个 mod 是 k * 2^m + 1 形式的素数，m >= 最大 NTT 长度的 log2
//   2. g 是 mod 的原根
//   3. 三个 mod 的乘积要能装下 int128_t（< 2^127）
//   4. mod < 2^31，保证 mul_mod 的 Barrett 路径不溢出
#define POLY_AVX_NTT_MOD1  998244353LL
#define POLY_AVX_NTT_G1    3LL
#define POLY_AVX_NTT_MOD2  1004535809LL
#define POLY_AVX_NTT_G2    3LL
#define POLY_AVX_NTT_MOD3  469762049LL
#define POLY_AVX_NTT_G3    3LL

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#if defined(POLY_AVX_USE_BOOST)
#include <boost/multiprecision/cpp_int.hpp>
#define POLY_AVX_HAS_BOOST 1
#else
#define POLY_AVX_HAS_BOOST 0
#endif
#else
#define POLY_AVX_HAS_BOOST 0
#endif

namespace poly_avx {
	
// 跨平台 128 位整数类型
#if POLY_AVX_HAS_BOOST
	typedef boost::multiprecision::cpp_int int128_t;
#else
	typedef __int128 int128_t;
#endif
	
	typedef std::complex<double> cd;
	typedef void (*pointwise_mul_func)(cd*, const cd*, int);
	
	const double PI = std::acos(-1.0);
	const double EPS = 1e-12;
	const cd I(0.0, 1.0);
	
	inline int next_pow2(int n) { int r = 1; while (r < n) r <<= 1; return r; }
	
// ==================== SIMD 复数乘法 ====================
	
	static void pointwise_mul_sse2(cd* A, const cd* B, int len) {
		const int step = 4;
		int i = 0;
		for (; i <= len - step; i += step) {
			_mm_prefetch((const char*)&A[i + step], _MM_HINT_T0);
			_mm_prefetch((const char*)&B[i + step], _MM_HINT_T0);
			for (int j = 0; j < step; ++j) {
				__m128d a = _mm_loadu_pd((double*)&A[i + j]);
				__m128d b = _mm_loadu_pd((double*)&B[i + j]);
				__m128d b_sw = _mm_shuffle_pd(b, b, 1);
				__m128d a_re = _mm_unpacklo_pd(a, a);
				__m128d a_im = _mm_unpackhi_pd(a, a);
				__m128d real = _mm_sub_pd(_mm_mul_pd(a_re, b), _mm_mul_pd(a_im, b_sw));
				__m128d imag = _mm_add_pd(_mm_mul_pd(a_re, b_sw), _mm_mul_pd(a_im, b));
				_mm_storeu_pd((double*)&A[i + j], _mm_unpacklo_pd(real, imag));
			}
		}
		for (; i < len; ++i) A[i] *= B[i];
	}
	
	static void pointwise_mul_sse3(cd* A, const cd* B, int len) {
		const int step = 4;
		int i = 0;
		for (; i <= len - step; i += step) {
			_mm_prefetch((const char*)&A[i + step], _MM_HINT_T0);
			_mm_prefetch((const char*)&B[i + step], _MM_HINT_T0);
			__m128d a0 = _mm_loadu_pd((double*)&A[i]);
			__m128d b0 = _mm_loadu_pd((double*)&B[i]);
			__m128d a1 = _mm_loadu_pd((double*)&A[i + 1]);
			__m128d b1 = _mm_loadu_pd((double*)&B[i + 1]);
			__m128d a2 = _mm_loadu_pd((double*)&A[i + 2]);
			__m128d b2 = _mm_loadu_pd((double*)&B[i + 2]);
			__m128d a3 = _mm_loadu_pd((double*)&A[i + 3]);
			__m128d b3 = _mm_loadu_pd((double*)&B[i + 3]);
			
#if defined(__FMA__)
			__m128d a0_ar = _mm_movedup_pd(a0);
			__m128d a0_ai = _mm_unpackhi_pd(a0, a0);
			__m128d b0_sw = _mm_shuffle_pd(b0, b0, 1);
			__m128d real0 = _mm_fnmadd_pd(a0_ai, b0_sw, _mm_mul_pd(a0_ar, b0));
			__m128d imag0 = _mm_fmadd_pd(a0_ar, b0_sw, _mm_mul_pd(a0_ai, b0));
			_mm_storeu_pd((double*)&A[i], _mm_shuffle_pd(real0, imag0, 0));
			
			__m128d a1_ar = _mm_movedup_pd(a1);
			__m128d a1_ai = _mm_unpackhi_pd(a1, a1);
			__m128d b1_sw = _mm_shuffle_pd(b1, b1, 1);
			__m128d real1 = _mm_fnmadd_pd(a1_ai, b1_sw, _mm_mul_pd(a1_ar, b1));
			__m128d imag1 = _mm_fmadd_pd(a1_ar, b1_sw, _mm_mul_pd(a1_ai, b1));
			_mm_storeu_pd((double*)&A[i + 1], _mm_shuffle_pd(real1, imag1, 0));
			
			__m128d a2_ar = _mm_movedup_pd(a2);
			__m128d a2_ai = _mm_unpackhi_pd(a2, a2);
			__m128d b2_sw = _mm_shuffle_pd(b2, b2, 1);
			__m128d real2 = _mm_fnmadd_pd(a2_ai, b2_sw, _mm_mul_pd(a2_ar, b2));
			__m128d imag2 = _mm_fmadd_pd(a2_ar, b2_sw, _mm_mul_pd(a2_ai, b2));
			_mm_storeu_pd((double*)&A[i + 2], _mm_shuffle_pd(real2, imag2, 0));
			
			__m128d a3_ar = _mm_movedup_pd(a3);
			__m128d a3_ai = _mm_unpackhi_pd(a3, a3);
			__m128d b3_sw = _mm_shuffle_pd(b3, b3, 1);
			__m128d real3 = _mm_fnmadd_pd(a3_ai, b3_sw, _mm_mul_pd(a3_ar, b3));
			__m128d imag3 = _mm_fmadd_pd(a3_ar, b3_sw, _mm_mul_pd(a3_ai, b3));
			_mm_storeu_pd((double*)&A[i + 3], _mm_shuffle_pd(real3, imag3, 0));
#else
			for (int j = 0; j < step; ++j) {
				__m128d a = _mm_loadu_pd((double*)&A[i + j]);
				__m128d b = _mm_loadu_pd((double*)&B[i + j]);
				__m128d b_sw = _mm_shuffle_pd(b, b, 1);
				__m128d m1 = _mm_mul_pd(a, b);
				__m128d m2 = _mm_mul_pd(a, b_sw);
				__m128d X = _mm_unpacklo_pd(m1, m2);
				__m128d Y = _mm_unpackhi_pd(m1, m2);
				_mm_storeu_pd((double*)&A[i + j], _mm_addsub_pd(X, Y));
			}
#endif
		}
		for (; i < len; ++i) A[i] *= B[i];
	}
	
#ifdef __AVX__
	static void pointwise_mul_avx(cd* A, const cd* B, int len) {
		const int step = 8;
		int i = 0;
		for (; i <= len - step; i += step) {
			_mm_prefetch((const char*)&A[i + step], _MM_HINT_T0);
			_mm_prefetch((const char*)&B[i + step], _MM_HINT_T0);
			__m256d a0 = _mm256_loadu_pd((double*)&A[i]);
			__m256d b0 = _mm256_loadu_pd((double*)&B[i]);
			__m256d a1 = _mm256_loadu_pd((double*)&A[i + 2]);
			__m256d b1 = _mm256_loadu_pd((double*)&B[i + 2]);
			__m256d a2 = _mm256_loadu_pd((double*)&A[i + 4]);
			__m256d b2 = _mm256_loadu_pd((double*)&B[i + 4]);
			__m256d a3 = _mm256_loadu_pd((double*)&A[i + 6]);
			__m256d b3 = _mm256_loadu_pd((double*)&B[i + 6]);
			
			__m256d b0_sw = _mm256_permute_pd(b0, 0x5);
			__m256d a0_ar = _mm256_permute_pd(a0, 0x0);
			__m256d a0_ai = _mm256_permute_pd(a0, 0xF);
			__m256d real0 = _mm256_fnmadd_pd(a0_ai, b0_sw, _mm256_mul_pd(a0_ar, b0));
			__m256d imag0 = _mm256_fmadd_pd(a0_ar, b0_sw, _mm256_mul_pd(a0_ai, b0));
			_mm256_storeu_pd((double*)&A[i], _mm256_shuffle_pd(real0, imag0, 0));
			
			__m256d b1_sw = _mm256_permute_pd(b1, 0x5);
			__m256d a1_ar = _mm256_permute_pd(a1, 0x0);
			__m256d a1_ai = _mm256_permute_pd(a1, 0xF);
			__m256d real1 = _mm256_fnmadd_pd(a1_ai, b1_sw, _mm256_mul_pd(a1_ar, b1));
			__m256d imag1 = _mm256_fmadd_pd(a1_ar, b1_sw, _mm256_mul_pd(a1_ai, b1));
			_mm256_storeu_pd((double*)&A[i + 2], _mm256_shuffle_pd(real1, imag1, 0));
			
			__m256d b2_sw = _mm256_permute_pd(b2, 0x5);
			__m256d a2_ar = _mm256_permute_pd(a2, 0x0);
			__m256d a2_ai = _mm256_permute_pd(a2, 0xF);
			__m256d real2 = _mm256_fnmadd_pd(a2_ai, b2_sw, _mm256_mul_pd(a2_ar, b2));
			__m256d imag2 = _mm256_fmadd_pd(a2_ar, b2_sw, _mm256_mul_pd(a2_ai, b2));
			_mm256_storeu_pd((double*)&A[i + 4], _mm256_shuffle_pd(real2, imag2, 0));
			
			__m256d b3_sw = _mm256_permute_pd(b3, 0x5);
			__m256d a3_ar = _mm256_permute_pd(a3, 0x0);
			__m256d a3_ai = _mm256_permute_pd(a3, 0xF);
			__m256d real3 = _mm256_fnmadd_pd(a3_ai, b3_sw, _mm256_mul_pd(a3_ar, b3));
			__m256d imag3 = _mm256_fmadd_pd(a3_ar, b3_sw, _mm256_mul_pd(a3_ai, b3));
			_mm256_storeu_pd((double*)&A[i + 6], _mm256_shuffle_pd(real3, imag3, 0));
		}
		for (; i < len; ++i) pointwise_mul_sse3(A + i, B + i, 1);
	}
#else
	static void pointwise_mul_avx(cd*, const cd*, int) {}
#endif
	
#if defined(__AVX512F__)
	static void pointwise_mul_avx512(cd* A, const cd* B, int len) {
		const int step = 16;
		int i = 0;
		for (; i <= len - step; i += step) {
			_mm_prefetch((const char*)&A[i + step], _MM_HINT_T0);
			_mm_prefetch((const char*)&B[i + step], _MM_HINT_T0);
			__m512d a0 = _mm512_loadu_pd((double*)&A[i]);
			__m512d b0 = _mm512_loadu_pd((double*)&B[i]);
			__m512d a1 = _mm512_loadu_pd((double*)&A[i + 4]);
			__m512d b1 = _mm512_loadu_pd((double*)&B[i + 4]);
			__m512d a2 = _mm512_loadu_pd((double*)&A[i + 8]);
			__m512d b2 = _mm512_loadu_pd((double*)&B[i + 8]);
			__m512d a3 = _mm512_loadu_pd((double*)&A[i + 12]);
			__m512d b3 = _mm512_loadu_pd((double*)&B[i + 12]);
			
			__m512d b0_sw = _mm512_permute_pd(b0, 0x55);
			__m512d real0 = _mm512_fnmadd_pd(_mm512_permute_pd(a0, 0xFF), b0_sw, _mm512_mul_pd(_mm512_permute_pd(a0, 0x00), b0));
			__m512d imag0 = _mm512_fmadd_pd(_mm512_permute_pd(a0, 0x00), b0_sw, _mm512_mul_pd(_mm512_permute_pd(a0, 0xFF), b0));
			_mm512_storeu_pd((double*)&A[i], _mm512_shuffle_pd(real0, imag0, 0));
			
			__m512d b1_sw = _mm512_permute_pd(b1, 0x55);
			__m512d real1 = _mm512_fnmadd_pd(_mm512_permute_pd(a1, 0xFF), b1_sw, _mm512_mul_pd(_mm512_permute_pd(a1, 0x00), b1));
			__m512d imag1 = _mm512_fmadd_pd(_mm512_permute_pd(a1, 0x00), b1_sw, _mm512_mul_pd(_mm512_permute_pd(a1, 0xFF), b1));
			_mm512_storeu_pd((double*)&A[i + 4], _mm512_shuffle_pd(real1, imag1, 0));
			
			__m512d b2_sw = _mm512_permute_pd(b2, 0x55);
			__m512d real2 = _mm512_fnmadd_pd(_mm512_permute_pd(a2, 0xFF), b2_sw, _mm512_mul_pd(_mm512_permute_pd(a2, 0x00), b2));
			__m512d imag2 = _mm512_fmadd_pd(_mm512_permute_pd(a2, 0x00), b2_sw, _mm512_mul_pd(_mm512_permute_pd(a2, 0xFF), b2));
			_mm512_storeu_pd((double*)&A[i + 8], _mm512_shuffle_pd(real2, imag2, 0));
			
			__m512d b3_sw = _mm512_permute_pd(b3, 0x55);
			__m512d real3 = _mm512_fnmadd_pd(_mm512_permute_pd(a3, 0xFF), b3_sw, _mm512_mul_pd(_mm512_permute_pd(a3, 0x00), b3));
			__m512d imag3 = _mm512_fmadd_pd(_mm512_permute_pd(a3, 0x00), b3_sw, _mm512_mul_pd(_mm512_permute_pd(a3, 0xFF), b3));
			_mm512_storeu_pd((double*)&A[i + 12], _mm512_shuffle_pd(real3, imag3, 0));
		}
		for (int j = len & ~15; j < len; ++j) pointwise_mul_sse3(A + j, B + j, 1);
	}
#else
	static void pointwise_mul_avx512(cd*, const cd*, int) {}
#endif
	
	static bool cpu_has_avx() {
#if defined(__GNUC__) || defined(__clang__)
		return __builtin_cpu_supports("avx");
#elif defined(_MSC_VER)
		int info[4]; __cpuidex(info, 1, 0); return (info[2] & (1 << 28)) != 0;
#else
		return false;
#endif
	}
	static bool cpu_has_avx512f() {
#if defined(__GNUC__) || defined(__clang__)
		return __builtin_cpu_supports("avx512f");
#elif defined(_MSC_VER)
		int info[4]; __cpuidex(info, 7, 0); return (info[1] & (1 << 16)) != 0;
#else
		return false;
#endif
	}
	static bool cpu_has_sse3() {
#if defined(__GNUC__) || defined(__clang__)
		return __builtin_cpu_supports("sse3");
#else
		return true;
#endif
	}
	
	static pointwise_mul_func pointwise_mul = pointwise_mul_sse2;
	static void init_cpu_dispatch() {
#ifdef __AVX512F__
		if (cpu_has_avx512f()) { pointwise_mul = pointwise_mul_avx512; return; }
#endif
#ifdef __AVX__
		if (cpu_has_avx()) { pointwise_mul = pointwise_mul_avx; return; }
#endif
		if (cpu_has_sse3()) { pointwise_mul = pointwise_mul_sse3; return; }
		pointwise_mul = pointwise_mul_sse2;
	}
	namespace { struct AutoInit { AutoInit() { init_cpu_dispatch(); } } auto_init; }
	
// ==================== FFT ====================
	template <typename F>
	void fft(std::complex<F>* a, int n, bool invert) {
		for (int i = 1, j = 0; i < n; ++i) {
			int bit = n >> 1;
			for (; j & bit; bit >>= 1) j ^= bit;
			j ^= bit;
			if (i < j) std::swap(a[i], a[j]);
		}
		for (int len = 2; len <= n; len <<= 1) {
			F ang = 2.0 * PI / len * (invert ? -1.0 : 1.0);
			std::complex<F> wlen(std::cos(ang), std::sin(ang));
			for (int i = 0; i < n; i += len) {
				std::complex<F> w(1.0, 0.0);
				for (int j = 0; j < len / 2; ++j) {
					std::complex<F> u = a[i + j];
					std::complex<F> v = a[i + j + len / 2] * w;
					a[i + j] = u + v;
					a[i + j + len / 2] = u - v;
					w *= wlen;
				}
			}
		}
		if (invert) for (int i = 0; i < n; ++i) a[i] /= n;
	}
	
// ==================== 卷积 ====================
	inline std::vector<double> convolution(const std::vector<double>& a, const std::vector<double>& b, int lim) {
		if (a.empty() || b.empty()) return std::vector<double>();
		int n = (int)a.size(), m = (int)b.size(), sz = n + m - 1;
		if (sz <= 64) {
			int res_sz = (lim == -1 || lim > sz) ? sz : lim;
			if (res_sz <= 0) return std::vector<double>(); // 防呆
			std::vector<double> res;
			res.resize(res_sz, 0.0); // 🚨 用 resize 代替构造，GCC 的警告有时会消失
			for (int i = 0; i < n; ++i)
				for (int j = 0; j < m && i + j < res_sz; ++j)
					res[i + j] += a[i] * b[j];
			return res;
		}
		int N = next_pow2(sz);
		std::vector<cd> A(N, 0.0), B(N, 0.0);
		for (int i = 0; i < n; ++i) A[i] = cd(a[i], 0.0);
		for (int i = 0; i < m; ++i) B[i] = cd(b[i], 0.0);
		fft(&A[0], N, false); fft(&B[0], N, false);
		pointwise_mul(&A[0], &B[0], N);
		fft(&A[0], N, true);
		int res_sz = (lim < sz) ? lim : sz;
		std::vector<double> res(res_sz);
		for (int i = 0; i < res_sz; ++i) res[i] = A[i].real();
		return res;
	}
	
	inline std::vector<cd> convolution(const std::vector<cd>& a, const std::vector<cd>& b, int lim) {
		if (a.empty() || b.empty()) return std::vector<cd>();
		int n = (int)a.size(), m = (int)b.size(), sz = n + m - 1;
		if (sz <= 64) {
			int res_sz = (lim == -1 || lim > sz) ? sz : lim;
			if (res_sz <= 0) return std::vector<cd>(); // 防呆
			std::vector<cd> res;
			res.resize(res_sz, cd(0.0,0.0)); // 🚨 用 resize 代替构造，GCC 的警告有时会消失
			for (int i = 0; i < n; ++i)
				for (int j = 0; j < m && i + j < res_sz; ++j)
					res[i + j] += a[i] * b[j];
			return res;
		}
		int N = next_pow2(sz);
		std::vector<cd> A(N, 0.0), B(N, 0.0);
		for (int i = 0; i < n; ++i) A[i] = a[i];
		for (int i = 0; i < m; ++i) B[i] = b[i];
		fft(&A[0], N, false); fft(&B[0], N, false);
		pointwise_mul(&A[0], &B[0], N);
		fft(&A[0], N, true);
		int res_sz = (lim < sz) ? lim : sz;
		std::vector<cd> res(res_sz);
		for (int i = 0; i < res_sz; ++i) res[i] = A[i];
		return res;
	}
	
// ==================== NTT (三模数) ====================
	namespace ntt {
		const long long MOD  = POLY_AVX_NTT_MOD1;
		const long long MOD2 = POLY_AVX_NTT_MOD2;
		const long long MOD3 = POLY_AVX_NTT_MOD3;
		const long long G  = POLY_AVX_NTT_G1;
		const long long G2 = POLY_AVX_NTT_G2;
		const long long G3 = POLY_AVX_NTT_G3;
		// Barrett 约减：m < 2^31，要求输入 x < 2^64
		struct Barrett64 {
			unsigned long long m;
			unsigned long long im;    // floor(2^64 / m)
			unsigned long long r64;   // 2^64 mod m
			
			explicit Barrett64(unsigned long long mod)
			: m(mod)
			, im((unsigned long long)(((__int128)1 << 64) / mod))
			, r64((unsigned long long)(((__int128)1 << 64) % mod))
			{}
			
			// 返回 x % m，要求 x < 2^64
			inline unsigned long long reduce(unsigned long long x) const {
				unsigned long long q = (unsigned long long)(((__int128)x * im) >> 64);
				unsigned long long r = x - q * m;
				if (r >= m) r -= m;
				return r;
			}
		};
		
		inline const Barrett64& get_barrett(long long mod) {
			static const Barrett64 b1((unsigned long long)POLY_AVX_NTT_MOD1);
			static const Barrett64 b2((unsigned long long)POLY_AVX_NTT_MOD2);
			static const Barrett64 b3((unsigned long long)POLY_AVX_NTT_MOD3);
			if (mod == POLY_AVX_NTT_MOD1)  return b1;
			if (mod == POLY_AVX_NTT_MOD2) return b2;
			if (mod == POLY_AVX_NTT_MOD3)  return b3;
			return b1;
		}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma intrinsic(_umul128, _udiv128)
#endif
		
		inline long long mul_mod(long long a, long long b, long long mod) {
#if defined(_MSC_VER) && !defined(__clang__)
			unsigned __int64 a_abs = (a < 0) ? (unsigned __int64)(-a) : (unsigned __int64)a;
			unsigned __int64 b_abs = (b < 0) ? (unsigned __int64)(-b) : (unsigned __int64)b;
			unsigned __int64 high, low;
			low = _umul128(a_abs, b_abs, &high);
			unsigned __int64 rem;
			_udiv128(high, low, (unsigned __int64)mod, &rem);
			long long r = (long long)rem;
			if ((a < 0) ^ (b < 0)) r = -r;
			if (r < 0) r += mod;
			return r;
#else
			if (a < 0) a += mod;
			if (b < 0) b += mod;
			if (mod == POLY_AVX_NTT_MOD1 || mod == POLY_AVX_NTT_MOD2 || mod == POLY_AVX_NTT_MOD3) {
				const Barrett64& bar = get_barrett(mod);
				return (long long)bar.reduce((unsigned long long)a * (unsigned long long)b);
			}
			return (long long)((__int128)a * b % mod);
#endif
		}
		
		inline long long mod_pow_mod(long long a, long long e, long long mod) {
			long long res = 1;
			while (e > 0) {
				if (e & 1) res = mul_mod(res, a, mod);
				a = mul_mod(a, a, mod);
				e >>= 1;
			}
			return res;
		}
		inline long long mod_inv_mod(long long a, long long mod) {
			return mod_pow_mod(a, mod - 2, mod);
		}
		
		inline long long mod_sqrt_mod(long long a, long long mod) {
			if (a == 0) return 0;
			if (mod_pow_mod(a, (mod - 1) / 2, mod) != 1) return -1;
			long long q = mod - 1, s = 0;
			while ((q & 1) == 0) { q >>= 1; ++s; }
			long long z = 2;
			while (mod_pow_mod(z, (mod - 1) / 2, mod) != mod - 1) ++z;
			long long m = s, c = mod_pow_mod(z, q, mod), t = mod_pow_mod(a, q, mod), r = mod_pow_mod(a, (q + 1) / 2, mod);
			while (t != 1) {
				long long i = 0, tmp = t;
				while (tmp != 1) { tmp = mul_mod(tmp, tmp, mod); ++i; if (i >= m) return -1; }
				long long b = c;
				for (long long j = 0; j < m - i - 1; ++j) b = mul_mod(b, b, mod);
				m = i; c = mul_mod(b, b, mod); t = mul_mod(t, c, mod); r = mul_mod(r, b, mod);
			}
			return r;
		}
		
		inline void transform_mod(std::vector<long long>& a, bool invert, long long mod, long long g) {
			int n = (int)a.size();
			for (int i = 1, j = 0; i < n; ++i) {
				int bit = n >> 1;
				for (; j & bit; bit >>= 1) j ^= bit;
				j ^= bit;
				if (i < j) std::swap(a[i], a[j]);
			}
			for (int len = 2; len <= n; len <<= 1) {
				long long wlen = mod_pow_mod(g, (mod - 1) / len, mod);
				if (invert) wlen = mod_inv_mod(wlen, mod);
				for (int i = 0; i < n; i += len) {
					long long w = 1;
					for (int j = 0; j < len / 2; ++j) {
						long long u = a[i + j];
						long long v = mul_mod(a[i + j + len / 2], w, mod);
						// u, v < mod < 2^31，u+v < 2^32，条件减法即可
						long long s = u + v;
						if (s >= mod) s -= mod;
						long long d = u - v;
						if (d < 0) d += mod;
						a[i + j] = s;
						a[i + j + len / 2] = d;
						w = mul_mod(w, wlen, mod);
					}
				}
			}
			if (invert) {
				long long inv_n = mod_inv_mod(n, mod);
				for (int i = 0; i < n; ++i) a[i] = mul_mod(a[i], inv_n, mod);
			}
		}
		
		inline std::vector<long long> convolution_mod(const std::vector<long long>& a, const std::vector<long long>& b,
													  long long mod, long long g, int lim = -1) {
			if (a.empty() || b.empty()) return std::vector<long long>();
			int n = (int)a.size(), m = (int)b.size(), sz = n + m - 1;
			
			// 小规模特判：sz <= 128 时朴素卷积更快
			if (sz <= 128) {
				int res_sz = (lim == -1 || lim > sz) ? sz : lim;
				std::vector<long long> res(res_sz, 0);
				for (int i = 0; i < n; ++i) {
					long long ai = ((a[i] % mod) + mod) % mod;
					if (ai == 0) continue;
					int jmax = m < res_sz - i ? m : res_sz - i;
					for (int j = 0; j < jmax; ++j) {
						long long bj = ((b[j] % mod) + mod) % mod;
						res[i + j] = (res[i + j] + mul_mod(ai, bj, mod)) % mod;
					}
				}
				return res;
			}
			
			int N = 1; while (N < sz) N <<= 1;
			std::vector<long long> A(N), B(N);
			for (int i = 0; i < n; ++i) A[i] = ((a[i] % mod) + mod) % mod;
			for (int i = 0; i < m; ++i) B[i] = ((b[i] % mod) + mod) % mod;
			transform_mod(A, false, mod, g);
			transform_mod(B, false, mod, g);
			for (int i = 0; i < N; ++i) A[i] = mul_mod(A[i], B[i], mod);
			transform_mod(A, true, mod, g);
			int res_sz = (lim == -1 || lim > sz) ? sz : lim;
			A.resize(res_sz);
			return A;
		}
		
		inline int128_t crt_combine(long long x1, long long x2, long long x3) {
			static bool init = false;
			static long long inv_m1_mod_m2, inv_m1m2_mod_m3;
			if (!init) {
				inv_m1_mod_m2 = mod_inv_mod(MOD, MOD2);
				inv_m1m2_mod_m3 = mod_inv_mod((long long)((int128_t)MOD * MOD2 % MOD3), MOD3);
				init = true;
			}
			long long t = mul_mod((x2 - x1) % MOD2, inv_m1_mod_m2, MOD2);
			int128_t y = x1 + (int128_t)MOD * t;
			long long y_mod_m3 = (long long)(y % (int128_t)MOD3);
			long long diff = (x3 - y_mod_m3) % MOD3;
			if (diff < 0) diff += MOD3;
			long long t3 = mul_mod(diff, inv_m1m2_mod_m3, MOD3);
			return y + (int128_t)MOD * MOD2 * t3;
		}
		
		inline std::vector<int128_t> convolution_multi_mod(const std::vector<long long>& a,
														   const std::vector<long long>& b, int lim = -1) {
			std::vector<long long> c1 = convolution_mod(a, b, MOD,  G,  lim);
			std::vector<long long> c2 = convolution_mod(a, b, MOD2, G2, lim);
			std::vector<long long> c3 = convolution_mod(a, b, MOD3, G3, lim);
			int sz = (int)c1.size();
			std::vector<int128_t> res(sz);
			for (int i = 0; i < sz; ++i) res[i] = crt_combine(c1[i], c2[i], c3[i]);
			return res;
		}
		
		// 向后兼容：单模数 convolution
		inline std::vector<long long> convolution(const std::vector<long long>& a, const std::vector<long long>& b, int lim = -1) {
			return convolution_mod(a, b, MOD, G, lim);
		}
	} // namespace ntt
	
// ==================== int128_t 输出 ====================
	inline std::ostream& operator<<(std::ostream& os, int128_t val) {
#if POLY_AVX_HAS_BOOST
		os << val;
#else
		if (val == 0) { os << '0'; return os; }
		std::string s;
		bool neg = (val < 0);
		if (neg) val = -val;
		while (val > 0) { s += char('0' + (int)(val % 10)); val /= 10; }
		if (neg) s += '-';
		std::reverse(s.begin(), s.end());
		os << s;
#endif
		return os;
	}
	
// ==================== Poly 模板类 ====================
	template <typename T>
	class Poly {
	public:
		std::vector<T> data;
		Poly() {}
		explicit Poly(int sz) : data(sz) {}
		explicit Poly(const T& value) : data(1, value) {}
		Poly(const std::vector<T>& v) : data(v) {}
		
		int size() const { return (int)data.size(); }
		void resize(int n) { data.resize(n); }
		void trim() { while (!data.empty() && std::abs(data.back()) < EPS) data.pop_back(); }
		
		T& operator[](int i) { return data[i]; }
		const T& operator[](int i) const { return data[i]; }
		
		Poly trunc(int n) const {
			Poly res = *this;
			if ((int)res.data.size() > n) res.data.resize(n);
			return res;
		}
		Poly mul_scalar(const T& s) const {
			Poly res(size());
			for (int i = 0; i < size(); ++i) res[i] = data[i] * s;
			return res;
		}
		Poly div_scalar(const T& s) const {
			Poly res(size());
			for (int i = 0; i < size(); ++i) res[i] = data[i] / s;
			return res;
		}
		Poly mul(const Poly& other, int lim = -1) const {
			if (data.empty() || other.data.empty()) return Poly();
			int total = size() + other.size() - 1;
			int l = (lim == -1) ? total : std::min(lim, total);
			return Poly(convolution(data, other.data, l));
		}
		std::pair<Poly, Poly> divmod(const Poly& rhs) const {
			assert(!rhs.data.empty() && std::abs(rhs.data.back()) > EPS);
			Poly A = *this; A.trim();
			Poly B = rhs;   B.trim();
			if (A.size() < B.size()) return std::make_pair(Poly(), A);
			int n = A.size() - B.size() + 1;
			std::vector<T> revA(A.data), revB(B.data);
			std::reverse(revA.begin(), revA.end());
			std::reverse(revB.begin(), revB.end());
			Poly revB_inv = Poly(revB).inv(n);
			Poly revQ = Poly(convolution(revA, revB_inv.data, n));
			revQ.data.resize(n);
			std::reverse(revQ.data.begin(), revQ.data.end());
			revQ.trim();
			Poly R = A - B * revQ;
			R.trim();
			return std::make_pair(revQ, R);
		}
		Poly operator/(const Poly& rhs) const { return divmod(rhs).first; }
		Poly operator%(const Poly& rhs) const { return divmod(rhs).second; }
		
		Poly operator+(const Poly& rhs) const {
			int n = std::max(size(), rhs.size());
			Poly res(n);
			for (int i = 0; i < n; ++i) {
				T a = (i < size()) ? data[i] : T(0);
				T b = (i < rhs.size()) ? rhs[i] : T(0);
				res[i] = a + b;
			}
			return res;
		}
		Poly operator-(const Poly& rhs) const {
			int n = std::max(size(), rhs.size());
			Poly res(n);
			for (int i = 0; i < n; ++i) {
				T a = (i < size()) ? data[i] : T(0);
				T b = (i < rhs.size()) ? rhs[i] : T(0);
				res[i] = a - b;
			}
			return res;
		}
		Poly operator-() const {
			Poly res(size());
			for (int i = 0; i < size(); ++i) res[i] = -data[i];
			return res;
		}
		Poly operator*(const T& s) const { return mul_scalar(s); }
		Poly operator*(const Poly& o) const { return mul(o); }
		Poly operator/(const T& s) const { return div_scalar(s); }
		
		bool operator==(const Poly& rhs) const {
			int n = std::max(size(), rhs.size());
			for (int i = 0; i < n; ++i) {
				T a = (i < size()) ? data[i] : T(0);
				T b = (i < rhs.size()) ? rhs[i] : T(0);
				if (!(a == b)) return false;
			}
			return true;
		}
		bool operator!=(const Poly& rhs) const { return !(*this == rhs); }
		
		Poly& operator+=(const Poly& rhs) { *this = *this + rhs; return *this; }
		Poly& operator-=(const Poly& rhs) { *this = *this - rhs; return *this; }
		Poly& operator*=(const T& s) { *this = mul_scalar(s); return *this; }
		Poly& operator/=(const T& s) { *this = div_scalar(s); return *this; }
		Poly& operator*=(const Poly& rhs) { *this = mul(rhs); return *this; }
		
		Poly deriv() const {
			if (data.empty()) return Poly();
			Poly res(size() - 1);
			for (int i = 1; i < size(); ++i) res[i - 1] = T(i) * data[i];
			return res;
		}
		Poly integ() const {
			Poly res(size() + 1);
			res[0] = T(0);
			for (int i = 0; i < size(); ++i) res[i + 1] = data[i] / T(i + 1);
			return res;
		}
		Poly inv(int n) const {
			assert(!data.empty() && std::abs(data[0]) > EPS);
			if (n <= 64) {
				Poly res(n);
				T a0_inv = T(1) / data[0];
				res.data[0] = a0_inv;
				for (int k = 1; k < n; ++k) {
					T sum = T(0);
					for (int i = 1; i <= k && i < size(); ++i) sum += data[i] * res.data[k - i];
					res.data[k] = -a0_inv * sum;
				}
				return res;
			}
			Poly res(T(1) / data[0]);
			int m = 1;
			while (m < n) {
				m <<= 1;
				Poly tmp = this->trunc(m);
				Poly two(T(2));
				res = (res * (two - tmp * res)).trunc(m);
			}
			res.resize(n);
			return res;
		}
		Poly log(int n) const {
			assert(!data.empty() && std::abs(data[0]) > EPS);
			if (std::abs(data[0] - T(1)) >= EPS) {
				T c = data[0];
				Poly A1 = (*this) / c;
				Poly logA1 = A1.log(n);
				logA1[0] += std::log(c);
				return logA1.trunc(n);
			}
			Poly A = trunc(n);
			return (A.deriv() * A.inv(n)).trunc(n - 1).integ().trunc(n);
		}
		Poly exp(int n) const {
			if (!data.empty() && std::abs(data[0]) > EPS) {
				T c = data[0];
				Poly B = (*this) - Poly(c);
				Poly expB = B.exp(n);
				return expB * std::exp(c);
			}
			if (n <= 64) {
				Poly res(T(1));
				Poly term(T(1));
				for (int k = 1; k < n; ++k) {
					term = (term * (*this)).trunc(n) / T(k);
					res = res + term;
				}
				return res.trunc(n);
			}
			Poly res(T(1));
			int m = 1;
			while (m < n) {
				m <<= 1;
				Poly tmp = this->trunc(m);
				Poly one(T(1));
				Poly delta = one - res.log(m) + tmp;
				res = (res * delta).trunc(m);
			}
			res.resize(n);
			return res;
		}
		Poly sqrt(int n) const {
			assert(!data.empty() && std::abs(data[0]) > EPS);
			if (n <= 64) {
				T a0 = data[0];
				T s0 = T(std::sqrt(std::abs(a0)));
				Poly res(n);
				res.data[0] = s0;
				for (int k = 1; k < n; ++k) {
					T sum = T(0);
					for (int i = 1; i <= k - 1; ++i) sum += res.data[i] * res.data[k - i];
					T ak = (k < size()) ? data[k] : T(0);
					res.data[k] = (ak - sum) / (T(2) * s0);
				}
				return res;
			}
			T a0 = data[0];
			Poly res(T(std::sqrt(std::abs(a0))));
			int m = 1;
			while (m < n) {
				m <<= 1;
				Poly A = this->trunc(m);
				Poly half(T(0.5));
				res = (res + A * res.inv(m)) * half;
				res.resize(m);
			}
			res.resize(n);
			return res;
		}
		Poly pow(int k, int n) const {
			assert(!data.empty() && std::abs(data[0]) > EPS);
			assert(k >= 0);
			Poly res(T(1));
			Poly base = *this;
			while (k > 0) {
				if (k & 1) res = (res * base).trunc(n);
				base = (base * base).trunc(n);
				k >>= 1;
			}
			res.resize(n);
			return res;
		}
		Poly pow(double k, int n) const {
			assert(!data.empty() && std::abs(data[0]) > EPS);
			Poly lnA = log(n);
			for (int i = 0; i < n; ++i) lnA[i] = lnA[i] * k;
			return lnA.exp(n);
		}
	};
	
	template <typename T> Poly<T> operator*(const T& s, const Poly<T>& p) { return p.mul_scalar(s); }
	template <typename T> Poly<T> operator/(const T& s, const Poly<T>& p) { return Poly<T>(s) * p.inv(p.size()); }
	
	template <typename T>
	std::ostream& operator<<(std::ostream& os, const Poly<T>& p) {
		for (int i = 0; i < p.size(); ++i) { if (i > 0) os << ' '; os << p[i]; }
		return os;
	}
	template <typename T>
	std::istream& operator>>(std::istream& is, Poly<T>& p) {
		p.data.clear();
		T val;
		while (is >> val) p.data.push_back(val);
		if (!is.eof()) is.clear();
		return is;
	}
	
	typedef Poly<double> PolyD;
	typedef Poly<std::complex<double> > PolyC;
	typedef Poly<int128_t> PolyI;
	
// ==================== 多模数辅助函数 ====================
	namespace detail {
		
		inline std::vector<long long> inv_mod_vec(const std::vector<long long>& a, int n,
												  long long mod, long long g) {
			if (n <= 64) {
				// 级数递推 O(n²)
				std::vector<long long> res(n, 0);
				long long a0_inv = ntt::mod_inv_mod(a[0] % mod, mod);
				res[0] = a0_inv;
				for (int k = 1; k < n; ++k) {
					long long sum = 0;
					for (int i = 1; i <= k && i < (int)a.size(); ++i)
						sum = (sum + ntt::mul_mod(a[i] % mod, res[k - i], mod)) % mod;
					res[k] = (mod - ntt::mul_mod(a0_inv, sum, mod)) % mod;
				}
				return res;
			}
			// 大 n 用牛顿迭代（原有代码）
			long long a0_inv = ntt::mod_inv_mod(a[0] % mod, mod);
			std::vector<long long> res(1, a0_inv);
			int m = 1;
			while (m < n) {
				m <<= 1;
				std::vector<long long> a_trunc(a.begin(), a.begin() + std::min((int)a.size(), m));
				a_trunc.resize(m, 0);
				// res = res * (2 - a * res) mod x^m
				std::vector<long long> t = ntt::convolution_mod(a_trunc, res, mod, g, m);
				t.resize(m, 0);
				for (int i = 0; i < m; ++i) t[i] = (mod - t[i]) % mod;
				t[0] = (t[0] + 2) % mod;
				res = ntt::convolution_mod(res, t, mod, g, m);
				res.resize(m, 0);
			}
			res.resize(n, 0);
			return res;
		}
		
		inline std::vector<long long> log_mod_vec(const std::vector<long long>& a, int n, long long mod, long long g) {
			std::vector<long long> inv_a = inv_mod_vec(a, n, mod, g);
			std::vector<long long> da;
			if ((int)a.size() > 1) {
				da.resize(a.size() - 1);
				for (int i = 1; i < (int)a.size(); ++i)
					da[i - 1] = ntt::mul_mod(a[i] % mod, i, mod);
			}
			std::vector<long long> prod = ntt::convolution_mod(da, inv_a, mod, g, n - 1);
			std::vector<long long> res(n, 0);
			for (int i = 0; i < n - 1 && i < (int)prod.size(); ++i)
				res[i + 1] = ntt::mul_mod(prod[i], ntt::mod_pow_mod(i + 1, mod - 2, mod), mod);
			return res;
		}
		
		inline std::vector<long long> exp_mod_vec(const std::vector<long long>& a, int n,
												  long long mod, long long g) {
			std::vector<long long> res(1, 1);
			int m = 1;
			while (m < n) {
				m <<= 1;
				std::vector<long long> a_trunc(a.begin(), a.begin() + std::min((int)a.size(), m));
				a_trunc.resize(m, 0);
				
				std::vector<long long> log_res = log_mod_vec(res, m, mod, g);
				std::vector<long long> delta(m, 0);
				delta[0] = 1;
				for (int i = 0; i < m; ++i) {
					delta[i] = (delta[i] - log_res[i] + a_trunc[i]) % mod;
					if (delta[i] < 0) delta[i] += mod;
				}
				res = ntt::convolution_mod(res, delta, mod, g, m);
				res.resize(m, 0);
			}
			res.resize(n, 0);
			return res;
		}
		
		inline std::vector<long long> sqrt_mod_vec(const std::vector<long long>& a, int n,
												   long long mod, long long g) {
			// 检测 A = 0
			bool all_zero = true;
			for (size_t i = 0; i < a.size(); ++i) {
				if (a[i] % mod != 0) { all_zero = false; break; }
			}
			if (all_zero) return std::vector<long long>(n, 0);   // sqrt(0) = 0
			
			long long a0 = ((a[0] % mod) + mod) % mod;
			
			// 常数项为 0 但非常数
			if (a0 == 0) {
				int min_deg = -1;
				for (int i = 0; i < (int)a.size(); ++i) {
					if (a[i] % mod != 0) { min_deg = i; break; }
				}
				if (min_deg == -1) return std::vector<long long>(n, 0);
				if (min_deg % 2 != 0) return std::vector<long long>();   // 最低次项奇数，无解
				
				int shift = min_deg / 2;
				if (shift >= n) return std::vector<long long>(n, 0);
				std::vector<long long> b(a.begin() + min_deg, a.end());
				std::vector<long long> sb = sqrt_mod_vec(b, n - shift, mod, g);
				if (sb.empty()) return std::vector<long long>();
				std::vector<long long> res(n, 0);
				for (int i = 0; i < (int)sb.size() && i + shift < n; ++i)
					res[i + shift] = sb[i];
				return res;
			}
			
			// 正常情况：常数项非零
			long long s0 = ntt::mod_sqrt_mod(a0, mod);
			if (s0 == -1) return std::vector<long long>();
			
			std::vector<long long> res(1, s0);
			int m = 1;
			while (m < n) {
				m <<= 1;
				std::vector<long long> a_trunc(a.begin(), a.begin() + std::min((int)a.size(), m));
				a_trunc.resize(m, 0);
				std::vector<long long> inv_res = inv_mod_vec(res, m, mod, g);
				std::vector<long long> prod = ntt::convolution_mod(a_trunc, inv_res, mod, g, m);
				prod.resize(m, 0);
				long long inv2 = ntt::mod_inv_mod(2, mod);
				res.resize(m, 0);
				for (int i = 0; i < m; ++i)
					res[i] = ntt::mul_mod((res[i] + prod[i]) % mod, inv2, mod);
			}
			res.resize(n, 0);
			return res;
		}
		
		inline std::vector<long long> to_mod_vec(const std::vector<int128_t>& a, long long mod) {
			std::vector<long long> r(a.size());
			
#if defined(_MSC_VER) && !defined(__clang__)
			for (size_t i = 0; i < a.size(); ++i) {
				int128_t v = a[i] % (int128_t)mod;
				if (v < 0) v += (int128_t)mod;
				r[i] = (long long)v;
			}
#else
			static const ntt::Barrett64 b1((unsigned long long)POLY_AVX_NTT_MOD1);
			static const ntt::Barrett64 b2((unsigned long long)POLY_AVX_NTT_MOD2);
			static const ntt::Barrett64 b3((unsigned long long)POLY_AVX_NTT_MOD3);
			const ntt::Barrett64* bar =
			(mod == POLY_AVX_NTT_MOD1)  ? &b1 :
			(mod == POLY_AVX_NTT_MOD2) ? &b2 :
			(mod == POLY_AVX_NTT_MOD3)  ? &b3 : NULL;
			
			for (size_t i = 0; i < a.size(); ++i) {
				int128_t x = a[i];
				bool neg = (x < 0);
				if (neg) x = -x;
				
				unsigned long long v;
				if (bar != NULL) {
					unsigned long long hi = (unsigned long long)(x >> 64);
					unsigned long long lo = (unsigned long long)x;
					unsigned long long hi_mod = bar->reduce(hi);
					unsigned long long t1 = bar->reduce(hi_mod * bar->r64);
					unsigned long long t2 = bar->reduce(lo);
					unsigned long long s = t1 + t2;
					if (s >= bar->m) s -= bar->m;
					v = s;
				} else {
					v = (unsigned long long)(x % (int128_t)mod);
				}
				
				if (neg && v != 0) v = (unsigned long long)mod - v;
				r[i] = (long long)v;
			}
#endif
			return r;
		}
		
		inline std::vector<int128_t> merge_three(const std::vector<long long>& r1,
												 const std::vector<long long>& r2,
												 const std::vector<long long>& r3, int n) {
			std::vector<int128_t> res(n);
			for (int i = 0; i < n; ++i) res[i] = ntt::crt_combine(r1[i], r2[i], r3[i]);
			return res;
		}
		
		inline std::vector<int128_t> multi_mul(const std::vector<int128_t>& a, const std::vector<int128_t>& b, int lim) {
			int n = (int)a.size(), m = (int)b.size(), s = n + m - 1;
			
			// 🚨 终极特判：如果结果长度较小，直接上 __int128 暴力卷积！
			if (s <= 4096) {
				int res_s = (lim == -1 || lim > s) ? s : lim;
				std::vector<int128_t> res(res_s, 0);
				for (int i = 0; i < n; ++i) {
					for (int j = 0; j < m && i + j < res_s; ++j) {
						res[i + j] += a[i] * b[j];
					}
				}
				return res;
			}
			
			std::vector<long long> v1 = to_mod_vec(a, ntt::MOD);
			std::vector<long long> v2 = to_mod_vec(a, ntt::MOD2);
			std::vector<long long> v3 = to_mod_vec(a, ntt::MOD3);
			std::vector<long long> w1 = to_mod_vec(b, ntt::MOD);
			std::vector<long long> w2 = to_mod_vec(b, ntt::MOD2);
			std::vector<long long> w3 = to_mod_vec(b, ntt::MOD3);
			std::vector<long long> c1 = ntt::convolution_mod(v1, w1, ntt::MOD,  ntt::G,  lim);
			std::vector<long long> c2 = ntt::convolution_mod(v2, w2, ntt::MOD2, ntt::G2, lim);
			std::vector<long long> c3 = ntt::convolution_mod(v3, w3, ntt::MOD3, ntt::G3, lim);
			int sz = (int)c1.size();
			std::vector<int128_t> res(sz);
			for (int i = 0; i < sz; ++i) res[i] = ntt::crt_combine(c1[i], c2[i], c3[i]);
			return res;
		}
		
		inline std::vector<int128_t> multi_inv(const std::vector<int128_t>& a, int n) {
			std::vector<long long> v1 = to_mod_vec(a, ntt::MOD);
			std::vector<long long> v2 = to_mod_vec(a, ntt::MOD2);
			std::vector<long long> v3 = to_mod_vec(a, ntt::MOD3);
			std::vector<long long> r1 = inv_mod_vec(v1, n, ntt::MOD,  ntt::G);
			std::vector<long long> r2 = inv_mod_vec(v2, n, ntt::MOD2, ntt::G2);
			std::vector<long long> r3 = inv_mod_vec(v3, n, ntt::MOD3, ntt::G3);
			return merge_three(r1, r2, r3, n);
		}
		
		inline std::vector<int128_t> multi_log(const std::vector<int128_t>& a, int n) {
			std::vector<long long> v1 = to_mod_vec(a, ntt::MOD);
			std::vector<long long> v2 = to_mod_vec(a, ntt::MOD2);
			std::vector<long long> v3 = to_mod_vec(a, ntt::MOD3);
			std::vector<long long> r1 = log_mod_vec(v1, n, ntt::MOD,  ntt::G);
			std::vector<long long> r2 = log_mod_vec(v2, n, ntt::MOD2, ntt::G2);
			std::vector<long long> r3 = log_mod_vec(v3, n, ntt::MOD3, ntt::G3);
			return merge_three(r1, r2, r3, n);
		}
		
		inline std::vector<int128_t> multi_exp(const std::vector<int128_t>& a, int n) {
			std::vector<long long> v1 = to_mod_vec(a, ntt::MOD);
			std::vector<long long> v2 = to_mod_vec(a, ntt::MOD2);
			std::vector<long long> v3 = to_mod_vec(a, ntt::MOD3);
			std::vector<long long> r1 = exp_mod_vec(v1, n, ntt::MOD,  ntt::G);
			std::vector<long long> r2 = exp_mod_vec(v2, n, ntt::MOD2, ntt::G2);
			std::vector<long long> r3 = exp_mod_vec(v3, n, ntt::MOD3, ntt::G3);
			return merge_three(r1, r2, r3, n);
		}
		
		// 手搓 int128_t 的整数平方根（二分法）
		inline int128_t isqrt128(int128_t n) {
			if (n < 0) return -1;
			if (n == 0) return 0;
			int128_t l = 1, r = n;
			int128_t ans = 1;
			while (l <= r) {
				int128_t mid = l + (r - l) / 2;
				if (mid <= n / mid) { // mid * mid <= n，防溢出写法
					ans = mid;
					l = mid + 1;
				} else {
					r = mid - 1;
				}
			}
			return ans;
		}
		
		inline std::vector<int128_t> multi_sqrt(const std::vector<int128_t>& a, int n) {
			std::vector<long long> v1 = to_mod_vec(a, ntt::MOD);
			std::vector<long long> v2 = to_mod_vec(a, ntt::MOD2);
			std::vector<long long> v3 = to_mod_vec(a, ntt::MOD3);
			
			std::vector<long long> r1 = sqrt_mod_vec(v1, n, ntt::MOD,  ntt::G);
			std::vector<long long> r2 = sqrt_mod_vec(v2, n, ntt::MOD2, ntt::G2);
			std::vector<long long> r3 = sqrt_mod_vec(v3, n, ntt::MOD3, ntt::G3);
			
			if (r1.empty() || r2.empty() || r3.empty()) return std::vector<int128_t>();
			
			// 🚨 核心修复：用 __int128 计算真实的常数项平方根 C
			int128_t C = isqrt128(a[0]);
			
			// 🚨 用真实的 C 对齐三个模数的符号
			long long target1 = (long long)(C % ntt::MOD);
			if (r1[0] != target1) {
				for (int i = 0; i < n; ++i) r1[i] = (ntt::MOD - r1[i]) % ntt::MOD;
			}
			
			long long target2 = (long long)(C % ntt::MOD2);
			if (r2[0] != target2) {
				for (int i = 0; i < n; ++i) r2[i] = (ntt::MOD2 - r2[i]) % ntt::MOD2;
			}
			
			long long target3 = (long long)(C % ntt::MOD3);
			if (r3[0] != target3) {
				for (int i = 0; i < n; ++i) r3[i] = (ntt::MOD3 - r3[i]) % ntt::MOD3;
			}
			
			return merge_three(r1, r2, r3, n);
		}
		
	} // namespace detail
	
// ==================== Poly<int128_t> 特化 ====================
	
	template <> inline Poly<int128_t> Poly<int128_t>::mul(const Poly<int128_t>& other, int lim) const {
		if (data.empty() || other.data.empty()) return Poly<int128_t>();
		return Poly<int128_t>(detail::multi_mul(data, other.data, lim));
	}
	
	template <> inline Poly<int128_t> Poly<int128_t>::inv(int n) const {
		assert(!data.empty() && data[0] != 0);
		
		// 🚨 终极特判：如果规模小，直接用 int128_t 递推，绝不去碰 CRT！
		if (n <= 128 && (data[0]==1 || data[0]==-1)) {
			Poly<int128_t> res(n);
			res.data[0] = data[0];
			for (int k = 1; k < n; ++k) {
				int128_t sum = 0;
				for (int i = 1; i <= k && i < size(); ++i) {
					sum += data[i] * res.data[k - i];
				}
				res.data[k] = -res.data[0] * sum;
			}
			return res;
		}
		
		return Poly<int128_t>(detail::multi_inv(data, n));
	}
	
	template <> inline Poly<int128_t> Poly<int128_t>::log(int n) const {
		assert(!data.empty() && data[0] == 1);
		return Poly<int128_t>(detail::multi_log(data, n));
	}
	
	template <> inline Poly<int128_t> Poly<int128_t>::exp(int n) const {
		assert(!data.empty() && data[0] == 0);
		return Poly<int128_t>(detail::multi_exp(data, n));
	}
	
	template <> inline Poly<int128_t> Poly<int128_t>::sqrt(int n) const {
		assert(!data.empty());
		return Poly<int128_t>(detail::multi_sqrt(data, n));
	}
	
	template <> inline Poly<int128_t> Poly<int128_t>::pow(int k, int n) const {
		assert(k >= 0);
		Poly<int128_t> res;
		res.data.push_back(1);
		Poly<int128_t> base = *this;
		while (k > 0) {
			if (k & 1) res = (res * base).trunc(n);
			base = (base * base).trunc(n);
			k >>= 1;
		}
		res.resize(n);
		return res;
	}
	
// 外部多模数精确乘法
	inline Poly<int128_t> mul_exact(const Poly<int128_t>& a, const Poly<int128_t>& b, int lim = -1) {
		if (a.data.empty() || b.data.empty()) return Poly<int128_t>();
		return Poly<int128_t>(detail::multi_mul(a.data, b.data, lim));
	}
	
// ==================== 三角函数 ====================
	inline PolyC to_complex(const PolyD& p) {
		PolyC res(p.size());
		for (int i = 0; i < p.size(); ++i) res[i] = cd(p[i], 0.0);
		return res;
	}
	
	inline void poly_sincos(const PolyD& A, int n, PolyD& sinA, PolyD& cosA) {
		PolyC Ac = to_complex(A.trunc(n));
		PolyC exp_iA = (Ac * I).exp(n);
		sinA = PolyD(n); cosA = PolyD(n);
		for (int i = 0; i < n; ++i) {
			cosA[i] = exp_iA[i].real();
			sinA[i] = exp_iA[i].imag();
		}
		PolyD s2 = (sinA * sinA).trunc(n);
		PolyD c2 = (cosA * cosA).trunc(n);
		PolyD inv_norm = (s2 + c2).sqrt(n).inv(n);
		sinA = (sinA * inv_norm).trunc(n);
		cosA = (cosA * inv_norm).trunc(n);
	}
	inline PolyD poly_sin(const PolyD& A, int n) { PolyD s, c; poly_sincos(A, n, s, c); return s; }
	inline PolyD poly_cos(const PolyD& A, int n) { PolyD s, c; poly_sincos(A, n, s, c); return c; }
	inline PolyD poly_tan(const PolyD& A, int n) { PolyD s, c; poly_sincos(A, n, s, c); return (s * c.inv(n)).trunc(n); }
	
	inline PolyD poly_asin(const PolyD& A, int n) {
		assert(A.data.empty() || std::abs(A[0]) < 1.0 - EPS);
		PolyD one(1.0);
		PolyD A2 = (A * A).trunc(n);
		PolyD integrand = (A.deriv() * (one - A2).sqrt(n).inv(n)).trunc(n - 1);
		PolyD res = integrand.integ().trunc(n);
		if (!res.data.empty()) res.data[0] = std::asin(A[0]);
		return res;
	}
	inline PolyD poly_acos(const PolyD& A, int n) {
		assert(A.data.empty() || std::abs(A[0]) < 1.0 - EPS);
		PolyD asin_res = poly_asin(A, n);
		PolyD res = asin_res * (-1.0);
		res.data[0] = PI / 2.0 - std::asin(A[0]);
		return res;
	}
	inline PolyD poly_atan(const PolyD& A, int n) {
		PolyD one(1.0);
		PolyD A2 = (A * A).trunc(n);
		PolyD integrand = (A.deriv() * (one + A2).inv(n)).trunc(n - 1);
		PolyD res = integrand.integ().trunc(n);
		res.data[0] = std::atan(A[0]);
		return res;
	}
	
	inline void poly_sinhcosh(const PolyD& A, int n, PolyD& sinhA, PolyD& coshA) {
		PolyC Ac = to_complex(A.trunc(n));
		PolyC expA = Ac.exp(n);
		PolyC expmA = (Ac * (-1.0)).exp(n);
		sinhA = PolyD(n); coshA = PolyD(n);
		for (int i = 0; i < n; ++i) {
			sinhA[i] = (expA[i] - expmA[i]).real() * 0.5;
			coshA[i] = (expA[i] + expmA[i]).real() * 0.5;
		}
		PolyD s2 = (sinhA * sinhA).trunc(n);
		PolyD c2 = (coshA * coshA).trunc(n);
		PolyD inv_norm = (c2 - s2).sqrt(n).inv(n);
		sinhA = (sinhA * inv_norm).trunc(n);
		coshA = (coshA * inv_norm).trunc(n);
	}
	inline PolyD poly_sinh(const PolyD& A, int n) { PolyD s, c; poly_sinhcosh(A, n, s, c); return s; }
	inline PolyD poly_cosh(const PolyD& A, int n) { PolyD s, c; poly_sinhcosh(A, n, s, c); return c; }
	inline PolyD poly_tanh(const PolyD& A, int n) { PolyD s, c; poly_sinhcosh(A, n, s, c); return (s * c.inv(n)).trunc(n); }
	
	inline PolyD poly_log1p(const PolyD& A, int n) {
		assert(A.data.empty() || std::abs(A[0]) < EPS);
		PolyD one(1.0);
		return (one + A).log(n);
	}
	inline PolyD poly_asinh(const PolyD& A, int n) {
		PolyD one(1.0);
		PolyD A2 = (A * A).trunc(n);
		PolyD integrand = (A.deriv() * (one + A2).sqrt(n).inv(n)).trunc(n - 1);
		PolyD res = integrand.integ().trunc(n);
		double a0 = A[0];
		res.data[0] = std::log(a0 + std::sqrt(a0 * a0 + 1.0));
		return res;
	}
	inline PolyD poly_acosh(const PolyD& A, int n) {
		assert(!A.data.empty() && A.data[0] > 1.0 + EPS);
		double c = A.data[0];
		double acosh_c = std::log(c + std::sqrt(c * c - 1.0));
		PolyD one(1.0);
		PolyD t = A - one;
		PolyD two(2.0);
		PolyD t2 = (t * t).trunc(n);
		PolyD inner = (t * two + t2).trunc(n);
		PolyD sqrt_term = inner.sqrt(n);
		PolyD sum = t + sqrt_term;
		double d = sum[0];
		PolyD temp = sum - PolyD(d);
		if (!temp.data.empty()) temp.data[0] = 0.0;
		PolyD shifted = temp * (1.0 / (1.0 + d));
		PolyD res = poly_log1p(shifted, n);
		res.data[0] = acosh_c;
		return res.trunc(n);
	}
	inline PolyD poly_atanh(const PolyD& A, int n) {
		assert(A.data.empty() || std::abs(A[0]) < 1.0 - EPS);
		PolyD one(1.0);
		PolyD A2 = (A * A).trunc(n);
		PolyD integrand = (A.deriv() * (one - A2).inv(n)).trunc(n - 1);
		PolyD res = integrand.integ().trunc(n);
		double a0 = A[0];
		res.data[0] = 0.5 * std::log((1.0 + a0) / (1.0 - a0));
		return res;
	}
	
// ==================== 扩展功能 ====================
	inline std::vector<double> factorial_table(int n) {
		std::vector<double> f(n);
		f[0] = 1.0;
		for (int i = 1; i < n; ++i) f[i] = f[i - 1] * i;
		return f;
	}
	inline std::vector<double> inv_factorial_table(int n) {
		std::vector<double> f = factorial_table(n);
		std::vector<double> inv(n);
		inv[n - 1] = 1.0 / f[n - 1];
		for (int i = n - 2; i >= 0; --i) inv[i] = inv[i + 1] * (i + 1);
		return inv;
	}
	inline PolyD poly_shift(const PolyD& A, double c, int n) {
		PolyD A_trunc = A.trunc(n);
		std::vector<double> fact = factorial_table(n);
		std::vector<double> inv_fact = inv_factorial_table(n);
		PolyD L(n), R(n);
		double cp = 1.0;
		for (int i = 0; i < n; ++i) {
			double ai = (i < A_trunc.size()) ? A_trunc[i] : 0.0;
			L[i] = ai * fact[i];
			R[n - 1 - i] = cp * inv_fact[i];
			cp *= c;
		}
		PolyD M = L * R;
		PolyD res(n);
		for (int i = 0; i < n; ++i) res[i] = M[n - 1 + i] * inv_fact[i];
		return res;
	}
	
	inline std::vector<double> multipoint_eval_naive(const PolyD& P, const std::vector<double>& pts) {
		std::vector<double> res(pts.size());
		for (size_t i = 0; i < pts.size(); ++i) {
			double val = 0.0, xp = 1.0;
			for (int j = 0; j < P.size(); ++j) { val += P[j] * xp; xp *= pts[i]; }
			res[i] = val;
		}
		return res;
	}
	
	struct EvalTree {
		int left, right;
		PolyD prod;
		EvalTree *lc, *rc;
		EvalTree(int l, int r) : left(l), right(r), prod(1.0), lc(NULL), rc(NULL) {}
	};
	inline EvalTree* build_eval_tree(const std::vector<double>& pts, int l, int r) {
		EvalTree* node = new EvalTree(l, r);
		if (r - l == 1) {
			PolyD factor(2);
			factor[0] = -pts[l]; factor[1] = 1.0;
			node->prod = factor;
		} else {
			int mid = (l + r) / 2;
			node->lc = build_eval_tree(pts, l, mid);
			node->rc = build_eval_tree(pts, mid, r);
			node->prod = (node->lc->prod * node->rc->prod).trunc(r - l + 1);
		}
		return node;
	}
	inline void delete_eval_tree(EvalTree* node) {
		if (!node) return;
		delete_eval_tree(node->lc); delete_eval_tree(node->rc); delete node;
	}
	inline void eval_rec(const PolyD& f, EvalTree* node, std::vector<double>& res) {
		if (node->right - node->left == 1) { res[node->left] = (f.size() == 0) ? 0.0 : f[0]; return; }
		PolyD r0 = f % node->lc->prod;
		PolyD r1 = f % node->rc->prod;
		eval_rec(r0, node->lc, res); eval_rec(r1, node->rc, res);
	}
	inline std::vector<double> multipoint_eval(const PolyD& P, const std::vector<double>& pts) {
		int k = (int)pts.size();
		if (k <= 32 || P.size() <= 32) return multipoint_eval_naive(P, pts);
		EvalTree* root = build_eval_tree(pts, 0, k);
		std::vector<double> res(k);
		PolyD f = P; f.trim();
		eval_rec(f, root, res); delete_eval_tree(root);
		return res;
	}
	inline PolyD multipoint_interpolate(const std::vector<double>& x, const std::vector<double>& y) {
		int n = (int)x.size();
		PolyD result(n);
		for (int i = 0; i < n; ++i) {
			double yi = y[i];
			PolyD Li(std::vector<double>(1, 1.0));
			double denom = 1.0;
			for (int j = 0; j < n; ++j) if (i != j) {
				PolyD factor(2); factor[0] = -x[j]; factor[1] = 1.0;
				Li = (Li * factor).trunc(n);
				denom *= (x[i] - x[j]);
			}
			double coeff = yi / denom;
			for (int k = 0; k < n; ++k) result[k] += coeff * Li[k];
		}
		return result;
	}
	inline std::pair<PolyD, PolyD> build_interp_rec(EvalTree* node, const std::vector<double>& w) {
		if (node->right - node->left == 1) {
			int idx = node->left;
			PolyD interp(1); interp[0] = w[idx];
			return std::make_pair(interp, node->prod);
		} else {
			std::pair<PolyD, PolyD> left = build_interp_rec(node->lc, w);
			std::pair<PolyD, PolyD> right = build_interp_rec(node->rc, w);
			PolyD interp = (left.first * right.second) + (right.first * left.second);
			return std::make_pair(interp, node->prod);
		}
	}
	inline PolyD multipoint_interpolate_fast(const std::vector<double>& x, const std::vector<double>& y) {
		int n = (int)x.size();
		if (n <= 32) return multipoint_interpolate(x, y);
		EvalTree* root = build_eval_tree(x, 0, n);
		PolyD prod = root->prod;
		PolyD dprod = prod.deriv();
		std::vector<double> deriv_vals(n);
		eval_rec(dprod, root, deriv_vals);
		std::vector<double> w(n);
		for (int i = 0; i < n; ++i) w[i] = y[i] / deriv_vals[i];
		std::pair<PolyD, PolyD> result = build_interp_rec(root, w);
		delete_eval_tree(root);
		return result.first;
	}
	
	inline PolyD poly_composite(const PolyD& A, const PolyD& B, int n) {
		assert(B.data.empty() || std::abs(B[0]) < EPS);
		if (A.size() == 0) return PolyD(n);
		int L = (int)std::sqrt((double)n) + 1;
		std::vector<PolyD> B_pow(L + 1);
		B_pow[0] = PolyD(1.0);
		for (int i = 1; i <= L; ++i) B_pow[i] = (B_pow[i - 1] * B).trunc(n);
		PolyD res;
		for (int i = L - 1; i >= 0; --i) {
			if (!res.data.empty()) res = (res * B_pow[L]).trunc(n);
			PolyD sum;
			for (int j = 0; j < L && i * L + j < A.size(); ++j) {
				double c = A[i * L + j];
				if (std::abs(c) > EPS) sum = (sum + B_pow[j] * c).trunc(n);
			}
			res = (res + sum).trunc(n);
		}
		res.resize(n);
		return res;
	}
	inline PolyD poly_reversion(const PolyD& F, int n) {
		assert(F.data.size() >= 2 && std::abs(F[0]) < EPS && std::abs(F[1]) > EPS);
		PolyD G;
		G.data.push_back(0.0); G.data.push_back(1.0 / F[1]);
		int m = 2;
		while (m < n) {
			m <<= 1;
			PolyD F_trunc = F.trunc(m);
			PolyD FG = poly_composite(F_trunc, G, m);
			PolyD x_poly(2); x_poly[0] = 0.0; x_poly[1] = 1.0;
			PolyD diff = (FG - x_poly).trunc(m);
			PolyD dF = F.deriv().trunc(m);
			PolyD dFG = poly_composite(dF, G, m);
			if (std::abs(dFG[0]) < EPS) dFG[0] = F[1];
			PolyD inv_dFG = dFG.inv(m);
			G = (G - diff * inv_dFG).trunc(m);
			G[0] = 0.0;
		}
		G.resize(n);
		return G;
	}
	inline PolyD poly_erf(int n) {
		std::vector<double> c(n, 0.0);
		double f = 2.0 / std::sqrt(PI);
		double fact = 1.0;
		for (int k = 0; 2 * k + 1 < n; ++k) {
			int i = 2 * k + 1;
			c[i] = f * ((k % 2) ? -1.0 : 1.0) / (fact * (2 * k + 1));
			fact *= (k + 1);
		}
		return PolyD(c);
	}
	inline PolyD poly_erf(const PolyD& A, int n) {
		if (A.data.empty()) return PolyD(n);
		PolyD erf_series = poly_erf(n);
		PolyD res = poly_composite(erf_series, A, n);
		if (!res.data.empty()) res.data[0] = 0.0;
		return res;
	}
	inline PolyD poly_bessel_J0(int n) {
		std::vector<double> c(n, 0.0);
		double val = 1.0;
		for (int k = 0; 2 * k < n; ++k) {
			int i = 2 * k;
			c[i] = (k % 2 ? -val : val);
			val /= (4.0 * (k + 1) * (k + 1));
		}
		return PolyD(c);
	}
	inline PolyD poly_erfc(int n) {
		PolyD erf_series = poly_erf(n);
		PolyD one(1.0);
		return (one - erf_series).trunc(n);
	}
	inline PolyD poly_bessel_J1(int n) {
		std::vector<double> c(n, 0.0);
		for (int k = 0; 2 * k + 1 < n; ++k) {
			int i = 2 * k + 1;
			// 直接算 2^{2k+1} · k! · (k+1)!
			double denom = std::pow(2.0, 2 * k + 1);
			for (int j = 1; j <= k; ++j) denom *= j;          // k!
			for (int j = 1; j <= k + 1; ++j) denom *= j;      // (k+1)!
			double sign = (k % 2) ? -1.0 : 1.0;
			c[i] = sign / denom;
		}
		return PolyD(c);
	}
	
} // namespace poly_avx

#endif // POLY_AVX_HPP
