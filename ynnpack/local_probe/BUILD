# Local probe for the riscv64 YNNPACK plumbing (step 1). Not for upstream:
# copy this directory to ynnpack/local_probe/ and list it in .git/info/exclude.
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("//ynnpack:build_defs.bzl", "ynn_cc_library")

# Wired exactly like a dot kernel file: built with the riscv64_rvv copts only
# when that arch is enabled, and exporting YNN_ARCH_RISCV64_RVV to dependents.
ynn_cc_library(
    name = "probe_rvv",
    per_arch_srcs = {"riscv64_rvv": ["probe_rvv.cc"]},
    deps = ["//ynnpack/base"],
)

cc_binary(
    name = "probe",
    srcs = ["probe.cc"],
    deps = [
        ":probe_rvv",
        "//ynnpack/base",
    ],
)
