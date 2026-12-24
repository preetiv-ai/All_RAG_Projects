# Git things I keep forgetting

## Undo the last commit but keep the work
`git reset --soft HEAD~1` leaves the changes staged.

## Find the commit that broke something
`git bisect start`, mark one bad and one good commit, then test each step. It took 7 steps to search 100 commits.

## Recover a deleted branch
`git reflog` still lists the old commit. Then `git branch rescued <hash>`.
