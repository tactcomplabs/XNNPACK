// Step 1 probe: reports what the build defined and what the runtime detected,
// and exits non-zero if they disagree with each other or with the kernel.
#include <cstdint>
#include <cstdio>
#if defined(__linux__)
#include <sys/auxv.h>
#endif

#include "ynnpack/base/arch.h"

namespace ynn {
#ifdef YNN_ARCH_RISCV64_RVV
size_t probe_rvv_vlen_bits();
size_t probe_rvv_min_vlen();
#endif
}  // namespace ynn

static void macro(const char* name, bool defined) {
  std::printf("  %-24s %s\n", name, defined ? "defined" : "-");
}

int main() {
  int failures = 0;
  std::printf("Compile-time macros in a generic (non-kernel) file:\n");
#ifdef YNN_ARCH_RISCV
  macro("YNN_ARCH_RISCV", true);
#else
  macro("YNN_ARCH_RISCV", false);
#endif
#ifdef YNN_ARCH_RISCV64
  macro("YNN_ARCH_RISCV64", true);
#else
  macro("YNN_ARCH_RISCV64", false);
#endif
#ifdef YNN_ARCH_RISCV64_RVV
  macro("YNN_ARCH_RISCV64_RVV", true);
#else
  macro("YNN_ARCH_RISCV64_RVV", false);
#endif
#ifdef YNN_ENABLE_FP64
  macro("YNN_ENABLE_FP64", true);
#else
  macro("YNN_ENABLE_FP64", false);
#endif
#ifdef __riscv_vector
  macro("__riscv_vector", true);
  std::printf("  FAIL: -march with V leaked into generic code; only per-arch files may use it\n");
  ++failures;
#else
  macro("__riscv_vector", false);
#endif

  const uint64_t flags = ynn::get_supported_arch_flags();
  std::printf("\nRuntime:\n  get_supported_arch_flags() = 0x%llx\n",
              static_cast<unsigned long long>(flags));
#ifdef YNN_ARCH_RISCV
  const bool rvv = ynn::is_arch_supported(ynn::arch_flag::rvv);
  std::printf("  arch_flag::rvv             %s\n", rvv ? "supported" : "not supported");
#if defined(__linux__)
  const bool hwcap_v = getauxval(AT_HWCAP) & (1ul << ('V' - 'A'));
  std::printf("  AT_HWCAP 'V' bit           %s\n", hwcap_v ? "set" : "clear");
  if (rvv != hwcap_v) {
    std::printf("  FAIL: arch_flag::rvv disagrees with AT_HWCAP\n");
    ++failures;
  }
#endif
#ifdef YNN_ARCH_RISCV64_RVV
  std::printf("  kernel file min VLEN       %zu (from -march)\n", ynn::probe_rvv_min_vlen());
  if (rvv) {
    // Safe only because of the check: this executes a vector instruction.
    std::printf("  VLEN on this core          %zu bits\n", ynn::probe_rvv_vlen_bits());
  }
#endif
#endif  // YNN_ARCH_RISCV

  std::printf("\n%s\n", failures ? "PROBE FAILED" : "probe ok");
  return failures != 0;
}

