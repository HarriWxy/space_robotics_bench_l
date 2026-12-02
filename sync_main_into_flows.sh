#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
remote_main=refs/remotes/origin/main

if git rev-parse --verify -q MERGE_HEAD >/dev/null; then
    printf '当前已有合并。请先运行 git merge --continue 或 git merge --abort。\n' >&2
    exit 1
fi

status=$(git status --porcelain=v1 --untracked-files=no --ignore-submodules=untracked)
if [[ -n "$status" ]]; then
    printf '请先处理已跟踪文件或子模块的改动。\n%s\n' "$status" >&2
    exit 1
fi

git fetch --no-tags --no-recurse-submodules origin "refs/heads/main:$remote_main"
git -c submodule.recurse=false switch --no-guess --no-overwrite-ignore flows

if git merge-base --is-ancestor "$remote_main" HEAD; then
    printf '本地 flows 已包含 origin/main 的更新。\n'
    exit 0
fi

check_untracked_path() {
    local untracked
    untracked=$(git --literal-pathspecs ls-files --others -- "$1")
    if [[ -n "$untracked" ]]; then
        printf '合并可能覆盖未跟踪的本地文件。请先移开路径 %q。\n' "$1" >&2
        exit 1
    fi
}

# The ort merge strategy can overwrite ignored files despite --no-overwrite-ignore.
git diff --no-renames --name-only --diff-filter=AMT -z "HEAD...$remote_main" -- |
    while IFS= read -r -d '' changed_path; do
        prefix=
        remaining=$changed_path
        while [[ "$remaining" == */* ]]; do
            prefix+=${remaining%%/*}
            remaining=${remaining#*/}
            if [[ -L "$prefix" || ( -e "$prefix" && ! -d "$prefix" ) ]]; then
                check_untracked_path "$prefix"
                continue 2
            fi
            prefix+=/
        done
        if [[ -e "$changed_path" || -L "$changed_path" ]]; then
            check_untracked_path "$changed_path"
        fi
    done

previous_head=$(git rev-parse HEAD)
if git -c submodule.recurse=false merge --no-ff --no-edit --no-autostash --no-overwrite-ignore "$remote_main"; then
    printf '已将 origin/main 合并到本地 flows，提交为 %s。\n' "$(git rev-parse --short HEAD)"
    if ! git diff --quiet --ignore-submodules=none "$previous_head" HEAD -- assets/srb_assets; then
        printf '资产子模块指针已更新。需要检出资产时，运行 git submodule update --init -- assets/srb_assets。\n'
    fi
else
    merge_status=$?
    if git rev-parse --verify -q MERGE_HEAD >/dev/null; then
        printf '合并尚未提交。解决冲突并暂存后，运行 git merge --continue。\n' >&2
        git diff --name-only --diff-filter=U >&2
        printf '要取消本次合并，可以运行 git merge --abort。\n' >&2
    fi
    exit "$merge_status"
fi
