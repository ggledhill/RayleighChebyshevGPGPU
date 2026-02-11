## RayleighChebyshevGPGPU

A high-performance eigenvalue solver library for computing the smallest eigenvalues and corresponding eigenvectors of large sparse symmetric or complex Hermitian matrices. Implements the **Rayleigh-Chebyshev procedure**, an iterative algorithm combining Chebyshev polynomial spectral filtering with subspace iteration.

**Reference**: Christopher R. Anderson, "A Rayleigh-Chebyshev procedure for finding the smallest eigenvalues and associated eigenvectors of large sparse Hermitian matrices," *Journal of Computational Physics*, Volume 229, Issue 19, September 2010.

### Solver Variants

The library provides three implementations as a C++17 header-only library:

| Variant | Header | Description |
|---------|--------|-------------|
| Standard | `RayleighChebyshev.h` | Templated for general linear operators; each thread gets its own operator copy |
| Large-Memory | `RayleighChebyshevLM.h` | Uses a single operator instance with batch `apply(std::vector<Vtype>&)` |
| GPU (CUDA) | `RayleighChebyshevLMCuda.h` | NVIDIA GPU-accelerated variant using CUDA, cuBLAS, cuSOLVER, and cuSPARSE |

### Algorithm Components

- **Chebyshev Polynomial Filtering** (`LanczosCpoly.h`, `LanczosCpolyOperator*.h`) — constructs and applies Lanczos C-polynomials to suppress unwanted eigenvalue components
- **Lanczos Spectral Estimation** (`LanczosMaxMinFinder.h`) — estimates min/max eigenvalue bounds via Lanczos iteration
- **Subspace Iteration** (`SubspaceIteration.h`) — iteratively refines eigenvector approximations with configurable buffer sizes
- **Rayleigh-Ritz Projection** — projects operator onto working subspace and solves small eigenproblems via LAPACK (`dsyev_`/`zhpevx_`) or Jacobi diagonalization
- **CUDA Kernels** (`cuda_kernels.cu`) — GPU-parallel scale, subtract, normalize, and residual operations using warp-level and block-level reductions

### Key Features

- Header-only, template-based design works with any vector/operator types meeting the required interface
- Multiple stopping conditions: eigenvalue convergence, residual-based, or combination
- Interval-based eigenvalue computation support
- Optional OpenMP parallelization
- Optional LAPACK dependency (falls back to Jacobi diagonalizer when compiled with `RC_WITHOUT_LAPACK_`)
- Performance timing instrumentation (enabled with `TIMING_` define)

### Prerequisites

- **Required**: C++17 compiler
- **Optional**: LAPACK, BLAS (`VBLAS_` define), OpenMP (`_OPENMP` / `-fopenmp`), CUDA Toolkit (for GPU variant, compute capability 6.0+)

### Compilation Examples

```bash
# Standard variant with OpenMP and LAPACK
g++ -std=c++17 -fopenmp -llapack program.cpp

# Without LAPACK (uses Jacobi fallback)
g++ -std=c++17 -DRC_WITHOUT_LAPACK_ program.cpp

# CUDA variant
nvcc -std=c++17 -arch=sm_60 program.cu -lcudart -lcublas -lcusolver -lcusparse
```

### Versioning
Release : 2.0.1
### Date
September 17, 2024
### Authors
Chris Anderson (UCLA Department of Mathematics)
### License
GPLv3  For a copy of the GNU General Public License see <http://www.gnu.org/licenses/>.




