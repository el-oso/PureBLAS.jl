#!/usr/bin/env bash
# Publish the faer comparison: rebuild its three artifacts from the faer caches and verify them.
#
#   docs/src/performance_faer.md   (the generated block only; the rest of the page is hand-written)
#   bench/faer_reference.tsv
#   docs/src/assets/faer_*.svg
#
#   bench/publish_faer.sh            # rebuild, verify, print the git add line
#   bench/publish_faer.sh --check    # write nothing: exit 1 if the committed artifacts are stale
#
# The faer caches (bench/faer_data_*.txt) are separate from the gate caches, so bench/publish.sh
# neither reads them nor rebuilds these files, and this script touches no gate artifact.
# Never commits, never pushes, never measures.
set -u
cd "$(dirname "$0")/.." || exit 2

ls bench/faer_data_*.txt >/dev/null 2>&1 || echo "no faer caches (bench/faer_data_*.txt): the page will say that nothing is measured yet"

if [ "${1:-}" != "--check" ]; then
    julia --project=bench bench/gen_faer.jl --write || { echo "BUILD FAILED: nothing published"; exit 2; }
fi

# Generate again into a temporary directory and compare byte for byte. After a rebuild this shows
# that the output is a pure function of the caches; with --check it shows whether the tree is current.
T="$(mktemp -d)" || exit 2
trap 'rm -rf "$T"' EXIT INT TERM
julia --project=bench bench/gen_faer.jl "outdir=$T" || { echo "generate FAILED"; exit 2; }
stale=0
for f in "$T"/*; do
    b="$(basename "$f")"
    case "$b" in
        performance_faer.md) c="docs/src/$b" ;;
        faer_reference.tsv)  c="bench/$b" ;;
        *.svg)               c="docs/src/assets/$b" ;;
        *) echo "unexpected output $b"; exit 2 ;;
    esac
    if ! cmp -s "$f" "$c"; then echo "   STALE: $c"; stale=1; fi
done
if [ "$stale" -ne 0 ]; then
    echo "The faer artifacts differ from a fresh build of the current caches. Refresh with: bench/publish_faer.sh"
    exit 1
fi
echo "   the faer artifacts match a fresh build of the current caches"
[ "${1:-}" = "--check" ] && exit 0

echo
echo "commit these (nothing was committed or pushed):"
git status --short -- docs/src/performance_faer.md bench/faer_reference.tsv 'docs/src/assets/faer_*.svg'
echo
echo "   git add docs/src/performance_faer.md bench/faer_reference.tsv 'docs/src/assets/faer_*.svg'"
