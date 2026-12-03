/*
MIT License

Copyright (c) 2021 Parallel Applications Modelling Group - GMAP
	GMAP website: https://gmap.pucrs.br

	Pontifical Catholic University of Rio Grande do Sul (PUCRS)
	Av. Ipiranga, 6681, Porto Alegre - Brazil, 90619-900

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

------------------------------------------------------------------------------

The original NPB 3.4.1 version was written in Fortran and belongs to:
	http://www.nas.nasa.gov/Software/NPB/

------------------------------------------------------------------------------

The serial C++ version is a translation of the original NPB 3.4.1
Serial C++ version: https://github.com/GMAP/NPB-CPP/tree/master/NPB-SER

------------------------------------------------------------------------------

The OpenCilk version is a parallel implementation of the serial C++ version
OpenCilk version: https://github.com/GMAP/NPB-CPP/tree/master/NPB-CILK

This header holds the helpers shared by the OpenCilk benchmarks:

  npb_cilk::reduce<T, Op>(lo, hi, body)   deterministic block reduction
  npb_cilk::sum(lo, hi, body)             reduce<double, op_plus>
  npb_cilk::for_blocks(lo, hi, body)      parallel loop over fixed blocks
  npb_cilk::retain_heap_scratch()          keep freed heap scratch for reuse
  npb_cilk::nworkers_string()             worker count for the banner
  NPB_WSP_BEGIN() / NPB_WSP_END(tag)      Cilkscale work/span probes
*/

#ifndef NPB_CILK_HPP
#define NPB_CILK_HPP

#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#include <cstdio>
#if defined(__GLIBC__) || defined(__linux__)
#include <malloc.h>
#endif
#include <memory>
#include <new>
#include <type_traits>

/*
 * --------------------------------------------------------------------
 * Number of blocks used by npb_cilk::reduce. The partition of [lo, hi)
 * into blocks depends only on (hi - lo) and this constant, never on
 * the number of workers, so every reduction gives bit-identical results
 * at any CILK_NWORKERS. Override with -DNPB_CILK_NBLOCKS=<n>.
 * With NPB_CILK_NBLOCKS=1 every reduction runs exactly as in NPB-SER.
 * --------------------------------------------------------------------
 */
#ifndef NPB_CILK_NBLOCKS
#define NPB_CILK_NBLOCKS 256
#endif

namespace npb_cilk {

/* combine operators: apply(into, from) folds "from" into "into" */
struct op_plus{
	template<class T> static void apply(T& into, const T& from){ into += from; }
};
struct op_max{
	template<class T> static void apply(T& into, const T& from){ if(from > into){into = from;} }
};

/* first index of block b when [lo, lo+n) is cut into nb nearly equal blocks */
static inline long block_begin(long lo, long n, long nb, long b){
	return lo + (long)(((__int128)n * b) / nb);
}

#ifdef NPB_CILK_USE_REDUCERS
template<class T> static void reducer_identity(void* view){ new (view) T(); }
template<class T, class Op> static void reducer_reduce(void* left, void* right){
	Op::apply(*static_cast<T*>(left), *static_cast<const T*>(right));
	static_cast<T*>(right)->~T();
}
#endif

/*
 * --------------------------------------------------------------------
 * reduce: parallel reduction over the index range [lo, hi).
 *
 * body(begin, end, acc) must run the serial NPB-SER loop over
 * [begin, end), accumulating into acc exactly as NPB-SER accumulates
 * into its scalar. acc starts as T(), which must be the identity of Op
 * (0 for op_plus; also for op_max of non-negative values).
 * body is called once per block, so it may allocate per-block scratch
 * (DC-8).
 *
 * Default (DC-6): the range is cut into min(NPB_CILK_NBLOCKS, hi-lo)
 * fixed blocks; a cilk_for computes one partial per block and the
 * partials are combined serially in block order. Deterministic.
 *
 * -DNPB_CILK_USE_REDUCERS: same blocks, but the partials are folded
 * into an OpenCilk reducer (cilk_reducer) instead of an array. The
 * combine order then depends on scheduling, so the last bits of
 * floating-point results can change from run to run.
 *
 * T must be trivially copyable (plain numbers or structs of them).
 * --------------------------------------------------------------------
 */
template<class T, class Op = op_plus, class Body>
static T reduce(long lo, long hi, Body body){
	static_assert(std::is_trivially_copyable<T>::value,
			"npb_cilk::reduce needs a trivially copyable type");
	const long n = hi - lo;
	if(n <= 0){return T();}
	const long nb = n < (long)NPB_CILK_NBLOCKS ? n : (long)NPB_CILK_NBLOCKS;
	if(nb == 1){
		T acc = T();
		body(lo, hi, acc);
		return acc;
	}
#ifdef NPB_CILK_USE_REDUCERS
	T cilk_reducer(reducer_identity<T>, reducer_reduce<T, Op>) total = T();
	cilk_for(long b = 0; b < nb; b++){
		T acc = T();
		body(block_begin(lo, n, nb, b), block_begin(lo, n, nb, b+1), acc);
		T* view = &total; /* & on a reducer yields the current view */
		Op::apply(*view, acc);
	}
	return total;
#else
	std::unique_ptr<T[]> partial(new T[nb]);
	cilk_for(long b = 0; b < nb; b++){
		T acc = T();
		body(block_begin(lo, n, nb, b), block_begin(lo, n, nb, b+1), acc);
		partial[b] = acc;
	}
	T total = T();
	for(long b = 0; b < nb; b++){
		Op::apply(total, partial[b]);
	}
	return total;
#endif
}

/*
 * --------------------------------------------------------------------
 * for_blocks: parallel loop over [lo, hi) cut into the same fixed
 * blocks as reduce, min(NPB_CILK_NBLOCKS, hi-lo) of them.
 *
 * body(begin, end) runs the NPB-SER loop over [begin, end). Use it
 * when an iteration needs scratch too large for a Cilk fiber stack
 * (1 MiB by default): body allocates the scratch on the heap once
 * per block and frees it at the end (DC-8). Writes from different
 * blocks must not overlap.
 * --------------------------------------------------------------------
 */
template<class Body>
static void for_blocks(long lo, long hi, Body body){
	const long n = hi - lo;
	if(n <= 0){return;}
	const long nb = n < (long)NPB_CILK_NBLOCKS ? n : (long)NPB_CILK_NBLOCKS;
	if(nb == 1){
		body(lo, hi);
		return;
	}
	cilk_for(long b = 0; b < nb; b++){
		body(block_begin(lo, n, nb, b), block_begin(lo, n, nb, b+1));
	}
}

/*
 * --------------------------------------------------------------------
 * retain_heap_scratch: keep freed heap memory for reuse.
 *
 * With per-block heap scratch (DC-8) every block allocates and frees
 * its own buffers. glibc serves allocations above 128 KB with mmap
 * and gives large freed areas back to the system, so each block then
 * touches fresh, zero-filled pages: SP class A took 1.7x the NPB-SER
 * time, with 6.8 million page faults instead of 12 thousand. Raising
 * the mmap and trim thresholds keeps freed scratch in the allocator,
 * where the next block reuses it. Call once at the start of main.
 * Each worker holds at most one scratch set at a time, so the memory
 * kept is about (number of workers) x (one set).
 * --------------------------------------------------------------------
 */
static inline void retain_heap_scratch(){
#if defined(__GLIBC__)
	mallopt(M_MMAP_THRESHOLD, 32*1024*1024);  /* glibc maximum */
	mallopt(M_TRIM_THRESHOLD, 512*1024*1024);
#endif
}

/* convenience: sum of doubles */
template<class Body>
static double sum(long lo, long hi, Body body){
	return reduce<double, op_plus>(lo, hi, body);
}

/* number of Cilk workers, as a string for c_print_results (DC-5) */
static inline char* nworkers_string(){
	static char buf[16];
	snprintf(buf, sizeof(buf), "%u", __cilkrts_get_nworkers());
	return buf;
}

} /* namespace npb_cilk */

/*
 * --------------------------------------------------------------------
 * Cilkscale work/span probes around the timed region (DC-20).
 * Active only in TOOL=cilkscale / TOOL=cilkscale-benchmark builds;
 * the report goes to stdout or to the file named by CILKSCALE_OUT.
 * --------------------------------------------------------------------
 */
#ifdef NPB_CILKSCALE
#include <cilk/cilkscale.h>
#define NPB_WSP_BEGIN() wsp_t npb_wsp_start = wsp_getworkspan()
#define NPB_WSP_END(tag) wsp_dump(wsp_sub(wsp_getworkspan(), npb_wsp_start), (tag))
#else
#define NPB_WSP_BEGIN() ((void)0)
#define NPB_WSP_END(tag) ((void)0)
#endif

#endif /* NPB_CILK_HPP */
