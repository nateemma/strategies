#!/bin/zsh
# Install the agent-check git hooks into this repo's .git/hooks (docs/AGENT_CHECKS.md). Re-run after cloning.
#   zsh scripts/checks/install_git_hooks.sh
R=${0:A:h:h:h}
for h in pre-commit pre-push; do
  ln -sf "../../scripts/checks/git-$h" "$R/.git/hooks/$h" && chmod +x "$R/scripts/checks/git-$h" && echo "installed $h"
done
