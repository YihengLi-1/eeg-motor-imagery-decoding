#!/usr/bin/env bash
# Re-copy the latest versions of the result files behind the paper from the working project into this repository,
# replacing absolute paths and the local user's identity (login, git user.name / user.email, git remote owner) with
# placeholders. Reads the source tree; writes only inside this repository.
#
#   ./sync_results.sh [source_dir]        (default: $EEGFM_SRC, else ~/bci-project)
#
# A file that still matches an identity string after scrubbing is reported and not copied.
# heldout/results_physionet_bandpower*.json are not in the source tree; they were produced by heldout/bandpower_cho2017.py
# (MI_DATASET=physionet) for this repository and are left as they are.
set -euo pipefail
SRC="$(cd "${1:-${EEGFM_SRC:-$HOME/bci-project}}" && pwd)"
DST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$SRC" != "$DST" ] || { echo "source and destination are the same directory" >&2; exit 1; }

FILES=(
  # motor imagery, Tables 1 and 3 and the text (both bands, all models; later splits are appended as the queue runs)
  step3c_fullmatrix_results.json
  heldout/results_cho2017fix_matrix.json
  # sensorimotor-only channels (Table 4), CPU cross-check and LaBraM learning-rate check (Appendix)
  heldout/results_physionet_matrix_motor21.json
  heldout/results_cho2017fix_matrix_motor21.json
  'heldout/results_physionet_matrix_cpu*.json'
  'heldout/results_*_matrix_lr*.json'
  # continued pretraining (Table 2; first run with the head fitted on the control pool, Appendix)
  heldout/results_peek_pretrain_fix_headtrain.json
  heldout/results_peek_pretrain_fix.json
  # before the Cho2017 correction (Appendix history) and the excluded single-seed pilot
  heldout/results_cho2017_matrix.json
  heldout/results_peek_pretrain.json
  heldout/results_peek_pretrain_pilot_seed0.json
  # classical baselines and the ocular check
  heldout/results_physionet_riemann.json
  heldout/results_cho2017fix_riemann.json
  heldout/results_cho2017fix_bandpower.json
  heldout/results_eog_motor21.json
  heldout/results_eog_subject_level.json
  heldout/results_frozen_probe.json
  heldout/results_peek_probe.json
  heldout/results_eog_gazefree.json
  heldout/results_source_checks.json
  heldout/check_mps_groupconv_transformers.log
  # Cho2017 pre-cue check through MOABB's own loader
  heldout/moabb_develop_check/leakcheck_old.json
  heldout/moabb_develop_check/leakcheck_dev.json
  heldout/moabb_develop_check/leakcheck_dev_baseline.json
  # seizure detection: per-fold training results and the re-selected post-processing (per-patient metrics)
  seizure/results_szcore_siena_loso.json
  seizure/results_szcore_chbmit.json
  seizure/results_repostproc_loso.json
  seizure/results_repostproc_chbmit.json
)

# identity strings of whoever runs this, collected at run time so that none is written into the repository
IDS=("$(id -un)")
for k in user.name user.email; do
  v="$(git -C "$SRC" config "$k" 2>/dev/null || true)"; [ -n "$v" ] && IDS+=("$v")
done
name="$(git -C "$SRC" config user.name 2>/dev/null || true)"
if [ -n "$name" ]; then
  for w in $name; do [ ${#w} -ge 4 ] && IDS+=("$w"); done                    # each longer part of the name
  IDS+=("$(echo "$name" | awk '{for (i = NF; i > 0; i--) printf "%s%s", $i, (i > 1 ? " " : "")}')")   # reversed order
fi
email="$(git -C "$SRC" config user.email 2>/dev/null || true)"
[ -n "$email" ] && IDS+=("${email%@*}" "${email#*@}")
owner="$(git -C "$SRC" remote get-url origin 2>/dev/null | sed -nE 's#.*github\.com[:/]([^/]+)/.*#\1#p' || true)"
[ -n "$owner" ] && IDS+=("$owner")
export SYNC_IDS="$(printf '%s\n' "${IDS[@]}")" SYNC_SRC="$SRC"

scrub() {   # stdin -> stdout; the path patterns are bracketed so this file does not match its own anonymity check
  perl -pe '
    BEGIN { @ids = sort { length($b) <=> length($a) } grep { length } split /\n/, $ENV{SYNC_IDS}; $src = $ENV{SYNC_SRC}; }
    s{\Q$src\E/}{}g; s{\Q$src\E}{.}g;                                  # project paths -> relative
    s{(/pr[i]vate)?/tmp/[^"\s]*}{<path>}g;                             # temporary and scratch directories
    s{/Use[r]s/[^/"\s]+}{<home>}g; s{/home/[^/"\s]+}{<home>}g;         # any other home directory
    for my $x (@ids) { s/\Q$x\E/<anon>/gi }'
}

still_identifying() {   # exit 0 if the file still contains an identity string or an absolute home/tmp path
  local f="$1" x
  while IFS= read -r x; do [ -n "$x" ] && grep -qiF -- "$x" "$f" && return 0; done <<< "$SYNC_IDS"
  grep -qE '/Use[r]s/|/pr[i]vate/tmp/' "$f"
}

shopt -s nullglob
cd "$SRC"
n=0; skipped=0
tmp="$(mktemp)"; trap 'rm -f "$tmp"' EXIT
for pat in "${FILES[@]}"; do
  matches=( $pat )
  [ ${#matches[@]} -gt 0 ] || { echo "  not yet in source: $pat"; continue; }
  for f in "${matches[@]}"; do
    [ -f "$f" ] || { echo "  not yet in source: $f"; continue; }
    scrub < "$f" > "$tmp"
    if still_identifying "$tmp"; then echo "  NOT COPIED (identity string left after scrubbing): $f"; skipped=$((skipped + 1)); continue; fi
    if [[ "$f" == *.json ]] && command -v python3 >/dev/null && ! python3 -m json.tool "$tmp" > /dev/null 2>&1; then
      echo "  NOT COPIED (not valid JSON after scrubbing): $f"; skipped=$((skipped + 1)); continue
    fi
    mkdir -p "$DST/$(dirname "$f")"; cp "$tmp" "$DST/$f"; n=$((n + 1))
  done
done
echo "synced $n result files into $(basename "$DST")/; $skipped not copied"
[ "$skipped" -eq 0 ]
