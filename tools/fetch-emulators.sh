#!/bin/sh
# Download an emulator with wide vectors into emulators/, for appendix A:
# Intel SDE on x86-64 and a current QEMU on Arm. Both are for Linux.
# Usage: sh tools/fetch-emulators.sh
# Intel SDE is free to use under Intel's licence, which is in the archive.
# QEMU is under the GPL. They are not part of this repository.
set -eu
cd "$(dirname "$0")/.."
mkdir -p emulators
fetch() { # SHA256 URL
    part=$(mktemp)
    curl -fsSL --retry 5 --retry-all-errors -A "curl" -o "$part" "$2"
    echo "$1  $part" | sha256sum -c -
}
case $(uname -s)-$(uname -m) in
Linux-x86_64)
    [ -x emulators/sde/sde64 ] && exit
    fetch 3e09681a4580a9385fb9446b949797ac2a36478aa0af6486ccab96481361035c \
        https://downloadmirror.intel.com/934942/sde-external-10.17.0-2026-12-02-lin.tar.xz
    mkdir -p emulators/sde
    tar xJf "$part" -C emulators/sde --strip-components=1 ;;
Linux-aarch64)
    [ -x emulators/qemu-aarch64 ] && exit
    # qemu-user 11.1.4, from the archive of Debian
    fetch 7eef8b61694da300a22891f7bdc60b0b0f03462d0814318df53369f37b3551e1 \
        https://snapshot.debian.org/file/da3df14fd55e7a22741667e9df029b37573f7f8c
    dir=$(mktemp -d)
    dpkg-deb -x "$part" "$dir"
    cp "$dir/usr/bin/qemu-aarch64" emulators/
    rm -rf "$dir" ;;
*)  echo "no emulator for this system" ;;
esac
rm -f "${part:-}"
