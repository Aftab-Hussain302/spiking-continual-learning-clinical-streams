#!/bin/bash
# Put your Kaggle API token on this machine without showing it, and test it. Never type or paste a token into a chat.
#   bash scripts/cluster/kaggle_token.sh
# Before, on kaggle.com (signed in):
#   1. open https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification and accept the rules of the
#      competition ("Late Submission" or "Join the competition");
#   2. Settings -> API -> create a new token and copy it.
# An older kaggle.json works as well: paste the whole content of that file here, or copy the file to ~/.kaggle/kaggle.json.
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"; . "$REPO/scripts/cluster/paths.sh" || exit 2
COMP=hms-harmful-brain-activity-classification
mkdir -p "$HOME/.kaggle" && chmod 700 "$HOME/.kaggle"
if [ -s "$HOME/.kaggle/access_token" ] || [ -s "$HOME/.kaggle/kaggle.json" ]; then echo "a Kaggle credential is on this machine already (to replace it: rm ~/.kaggle/access_token ~/.kaggle/kaggle.json, then call again)"
else
  [ -t 0 ] || { echo "[STOP] call this in a terminal: it asks for the token"; exit 2; }
  printf "Paste the Kaggle token and press Enter (nothing is shown while you paste): "; IFS= read -rs T; echo
  T="$(printf '%s' "$T" | tr -d '[:space:]')"
  [ -n "$T" ] || { echo "[STOP] nothing was entered; nothing was saved"; exit 2; }
  case "$T" in "{"*) F="$HOME/.kaggle/kaggle.json" ;; *) F="$HOME/.kaggle/access_token" ;; esac          # the content of a kaggle.json begins with a brace
  ( umask 077; printf '%s\n' "$T" > "$F" ); chmod 600 "$F"; unset T
  echo "saved in $F, readable by you only"
fi
activate_env || { echo "the token is saved; it is tested when the environment exists (bash scripts/cluster/setup_env.sh, then call this again)"; exit 0; }
[ -z "${KAGGLE_API_TOKEN:-}" ] && [ -s "$HOME/.kaggle/access_token" ] && export KAGGLE_API_TOKEN="$(cat "$HOME/.kaggle/access_token")"
if kaggle competitions files "$COMP" > "$WORK/logs/kaggle_answer.txt" 2>&1; then echo "[ok] Kaggle accepts the credential and the rules of the competition are accepted: the data can be fetched"
elif grep -qE "No module named|ModuleNotFoundError|ImportError" "$WORK/logs/kaggle_answer.txt"; then
  echo "[STOP] the Kaggle tool itself does not start: $(tail -1 "$WORK/logs/kaggle_answer.txt")"
  echo "       This is not about your token, which is saved. Complete the environment (bash scripts/cluster/setup_env.sh), then call this again."; exit 2
else
  echo "[STOP] Kaggle refused. Its answer: $(tail -2 "$WORK/logs/kaggle_answer.txt" | tr '\n' ' ')"
  echo "       401 or 'Unauthenticated': the token is not valid (rm ~/.kaggle/access_token ~/.kaggle/kaggle.json and call again with a new one)."
  echo "       403 or 'Forbidden': accept the rules of the competition on its web page first (step 1 above), then call this again."; exit 2
fi
