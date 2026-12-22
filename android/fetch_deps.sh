#!/usr/bin/env bash
# The one dependency the Android build has that is not fetched by CMake:
# libadrenotools, which lets an unrooted phone load a driver the player imported.
#
# Pin a real upstream commit. Keeping this deterministic matters: without this
# dependency the app still runs, but Turnip cannot see Android's linker namespace
# (for example, libcutils.so) and the runtime silently falls back to system Vulkan.
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${REPOSITORY_ROOT}/third_party/libadrenotools"
REMOTE="${ADRENOTOOLS_REMOTE:-https://github.com/bylaws/libadrenotools.git}"
REVISION="${ADRENOTOOLS_REVISION:-8fae8ce254dfc1344527e05301e43f37dea2df80}"

if [ ! -d "${TARGET}/.git" ]; then
    mkdir -p "$(dirname "${TARGET}")"
    git clone --no-checkout "${REMOTE}" "${TARGET}"
fi

# Fetch and check out the pinned commit itself. Do not fall back to an
# unpinned default branch if a revision is missing.
git -C "${TARGET}" fetch --depth 1 origin "${REVISION}"
git -C "${TARGET}" checkout --force --detach FETCH_HEAD
git -C "${TARGET}" submodule sync --recursive
git -C "${TARGET}" submodule update --init --recursive --depth 1

test -f "${TARGET}/CMakeLists.txt"
test -f "${TARGET}/lib/linkernsbypass/CMakeLists.txt"

echo
echo "libadrenotools ready at $(git -C "${TARGET}" rev-parse --short HEAD)"
