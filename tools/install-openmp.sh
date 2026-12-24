#!/bin/sh
# Install what Clang needs for OpenMP. Usage: sh tools/install-openmp.sh
#   Ubuntu        libomp-18-dev
#   Apple Silicon libomp from Homebrew
#   Intel Mac     a build by the R project, because Homebrew would compile
#                 the library there, and cmake before it
set -eu
case "$(uname -s) $(uname -m)" in
Linux*)
    sudo apt-get update -qq
    sudo apt-get install -y -qq libomp-18-dev ;;
"Darwin arm64")
    brew install --quiet libomp ;;
Darwin*)
    # https://mac.r-project.org/openmp/ lists the builds. This one is for
    # Apple Clang 17.
    file=openmp-19.1.5-darwin20-Release.tar.gz
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    curl -fsSL -o "$work/$file" "https://mac.r-project.org/openmp/$file"
    echo "b5cb9ea68b217f165f84e0d1aef115b11524ba5513c14517da52fc40e61ef4ea  $work/$file" |
        shasum -a 256 -c -
    sudo tar xzf "$work/$file" -C / ;;
esac
