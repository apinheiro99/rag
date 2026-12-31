#!/usr/bin/env bash
# Shared by every project, byte for byte.
# Publishes a single-commit snapshot of the tested tree and keeps only its current release tag on
# GitHub. The deploy key and repository address come from protected CI/CD variables.
set -euo pipefail
[ -z "${CI_SERVER_TLS_CA_FILE:-}" ] || export GIT_SSL_CAINFO="$CI_SERVER_TLS_CA_FILE"
: "${GITHUB_SSH_KEY_B64:?}" "${GITHUB_REPOSITORY:?}"
tag=${RELEASE_TAG:?release tag required}
repository=$GITHUB_REPOSITORY
key=$(mktemp)
trap 'rm -f "$key"' EXIT
echo "$GITHUB_SSH_KEY_B64" | base64 -d > "$key"
git fetch --no-tags origin "refs/tags/$tag:refs/tags/$tag"
test "$(git rev-parse "refs/tags/$tag^{commit}")" = "$CI_COMMIT_SHA" || { echo "$tag is not the tested commit" >&2; exit 1; }
chmod 600 "$key"
export GIT_SSH_COMMAND="ssh -i '$key' -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$(dirname "$0")/github-known-hosts -o GlobalKnownHostsFile=/dev/null"
# Build a parentless commit from the tested tree. The CI commit remains the source of truth in GitLab.
tree=$(git rev-parse "$CI_COMMIT_SHA^{tree}")
snapshot=$(printf 'Release %s\n\nSource-Commit: %s\n' "$tag" "$CI_COMMIT_SHA" | \
  git -c user.name='GitLab CI' -c user.email='gitlab-ci@localhost' -c commit.gpgsign=false commit-tree "$tree")

# Replace GitHub main and the current version tag with the snapshot, then remove older release tags.
git push --force "$repository" "$snapshot:refs/heads/main" "$snapshot:refs/tags/$tag"
while read -r _ ref; do
  old_tag=${ref#refs/tags/}
  [ "$old_tag" = "$tag" ] && continue
  git push "$repository" ":$ref"
done < <(git ls-remote --refs --tags "$repository" 'refs/tags/v*')
echo "published $tag as a one-commit snapshot to GitHub"
