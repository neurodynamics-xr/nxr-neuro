#!/usr/bin/env bash
# The previous FINISHED run of this pull request's CI job (a run that passed or failed; a cancelled run leaves no list), for tools/ci_select.py.
# Prints `SINCE_ARGS=--since <the head it tested> --carry <its unpassed tests>` (to append to $GITHUB_ENV), or nothing: on the pull request's first run
# the whole pull request is selected. A later run then tests only what changed since that head, plus what that run left unpassed.
# Argument: the job's system (linux, macos), which names its artefact ci-pending-<system>. Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID, PR_NUMBER, PR_BRANCH.
set -u
system="$1"
out="${RUNNER_TEMP:-/tmp}/ci-previous"
runs=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow ci.yml --event pull_request --branch "$PR_BRANCH" --status completed --limit 30 \
       --json databaseId,conclusion --jq '.[] | select(.conclusion == "success" or .conclusion == "failure") | .databaseId') || exit 0
for id in $runs; do
  [ "$id" = "$GITHUB_RUN_ID" ] && continue
  rm -rf "$out"
  gh run download "$id" --repo "$GITHUB_REPOSITORY" --name "ci-pending-$system" --dir "$out" > /dev/null 2>&1 || continue   # no list: look further back
  read -r number head < "$out/run" || continue
  [ "$number" = "$PR_NUMBER" ] || exit 0          # the last finished run was an earlier pull request from this branch: this one starts afresh
  echo "previous finished run $id tested $head; tests it left unpassed: $(wc -l < "$out/names" | tr -d ' ')" >&2
  echo "SINCE_ARGS=--since $head --carry $out/names"
  exit 0
done
